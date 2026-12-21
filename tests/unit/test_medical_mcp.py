"""Real local MCP subprocesses; Mock model/search only, no external network."""
import copy
import json
from dataclasses import asdict
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.unit.test_research_workflow import offline
from tests.unit.test_research_tool_calling import DOC
from harness.core.context import AgentContext, LLMResponse, ToolCall
from harness.orchestrator.evidence import EvidenceError, EvidenceStore
from harness.tools.medical_mcp import MedicalMCPConnection, local_config
from harness.tools.pubmed import PubMedSearchTool


@pytest.fixture
def server_factory(tmp_path, monkeypatch):
    import mcp.client.stdio as stdio
    original = stdio._create_platform_compatible_process
    processes = []
    async def create(*args, **kwargs):
        process = await original(*args, **kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(stdio, '_create_platform_compatible_process', create)
    import socket
    original_connect = socket.socket.connect
    def local_only(sock, address):
        if not isinstance(address, tuple) or address[0] not in ('127.0.0.1', '::1'):
            raise AssertionError('NETWORK_FORBIDDEN')
        return original_connect(sock, address)
    monkeypatch.setattr(socket.socket, 'connect', local_only)
    def factory(mode='ok'):
        directory = tmp_path / mode
        directory.mkdir(exist_ok=True)
        data = dict(status='ok', records=[DOC], pmids=['1'], missing_pmids=[])
        if mode=='bad_source': data['records']=[{**DOC, 'source':'invented'}]
        if mode=='bad_url': data['records']=[{**DOC, 'pubmed_url':'https://other.invalid/1'}]
        if mode=='forged_ref': data['evidence_reference']={'tenant_id':'other'}
        (directory/'data.json').write_text(json.dumps(data),encoding='utf-8')
        script=directory/'fixture_server.py'
        script.write_text('''import asyncio, json, os, socket
from pathlib import Path
from harness.tools.medical_pubmed_server import serve
from harness.core.context import ToolResult
HERE=Path(__file__).parent
MODE=HERE.name
original_connect=socket.socket.connect
def local_only(sock,address):
    if not isinstance(address,tuple) or address[0] not in ("127.0.0.1","::1"): raise AssertionError("NETWORK_FORBIDDEN")
    return original_connect(sock,address)
socket.socket.connect=local_only
def mark(event):
    with (HERE/"events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"event":event,"pid":os.getpid()})+"\\n")
class Search:
    async def execute(self,ctx,args):
        mark("execute")
        if MODE=="disconnect": os._exit(17)
        if MODE=="timeout": await asyncio.sleep(30)
        if MODE=="error": raise ValueError("not exposed")
        return ToolResult(data=json.loads((HERE/"data.json").read_text(encoding="utf-8")))
async def wrong_discovery():
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool
    from harness.tools.pubmed import PubMedSearchTool
    server=Server("fixture")
    @server.list_tools()
    async def tools():
        item=Tool(name="forbidden" if MODE=="name" else "pubmed_search",description="fixture",inputSchema={} if MODE=="schema" else PubMedSearchTool.input_schema)
        return [item,item] if MODE=="count" else [item]
    async with stdio_server() as (r,w):
        await server.run(r,w,server.create_initialization_options())
mark("started")
try: asyncio.run(wrong_discovery() if MODE in {"name","schema","count"} else serve(Search()))
finally: mark("exited")
''', encoding='utf-8')
        cfg=local_config()
        cfg.command=[cfg.command[0],'-B',str(script)]
        return cfg,directory
    yield factory,processes
    # SDK closes/reaps the actual OS process, not a mocked disconnect assertion.
    assert all(p.returncode is not None for p in processes), [(p.pid,p.returncode) for p in processes]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,code', [('ok',None),('error','MCP_SERVICE_ERROR'),('timeout','MCP_TIMEOUT'),
    ('disconnect','MCP_TRANSPORT_FAILED'),('bad_source','MCP_INVALID_RESPONSE'),
    ('bad_url','MCP_INVALID_RESPONSE'),('forged_ref','MCP_INVALID_RESPONSE')])
async def test_real_transport(server_factory, tmp_path, mode, code):
    factory,processes=server_factory
    cfg,directory=factory(mode)
    snapshots=[]
    async def persist(name,value): snapshots.append(copy.deepcopy(value))
    conn=MedicalMCPConnection(persist,config=cfg)
    await conn.connect()
    try:
        assert conn.state['discovered_tools']==1 and conn.state['executions']==0
        if mode=='timeout': conn.tool.timeout_seconds=.2
        ctx=AgentContext(run_id='unit',tenant_id='t',agent_type='research',task='mock',memory=None,workspace_path=tmp_path)
        result=await conn.execute(ctx,{'query':'mock','max_results':1})
        assert result.error==code
        assert conn.state['executions']==1
        assert conn.state['successes']==(code is None)
        assert conn.state['failures']==(code is not None)
        if mode=='ok':
            duplicate=await conn.execute(ctx,{'query':'again'})
            assert duplicate.error=='MCP_DUPLICATE_EXECUTION' and conn.state['executions']==1
    finally:
        await conn.close()
    assert conn.state['lifecycle']==['connected','disconnected']
    events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
    assert [e['event'] for e in events].count('execute')==1
    assert events[0]['pid']==processes[-1].pid
    print(json.dumps(dict(mode=mode,pid=processes[-1].pid,exit_code=processes[-1].returncode,state=conn.state)))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['name','schema','count'])
async def test_discovery_rejected(server_factory, mode):
    cfg,_=server_factory[0](mode)
    conn=MedicalMCPConnection(AsyncMock(),config=cfg)
    with pytest.raises(EvidenceError,match='MCP_CONNECT_OR_DISCOVERY_FAILED'):
        await conn.connect()
    assert conn.state['executions']==0 and conn.closed


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['ok','invalid_name','invalid_args','duplicate','conflict','error','timeout','disconnect'])
async def test_native_job_mcp(offline, monkeypatch, redis_client, tmp_path, server_factory, mode):
    from harness.agents.research_workflow import build_research_review_plan
    from harness.llm.router import LLMRouter
    from harness.observability.trace_recorder import TraceRecorder
    from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key
    from harness.workers.research_workflow_job import _execute_workflow
    cfg,directory=server_factory[0](mode)
    monkeypatch.setattr('harness.tools.medical_mcp.local_config',lambda:cfg)
    monkeypatch.setenv('HARNESS_RESEARCH_TOOL_CALLING','1')
    monkeypatch.setenv('HARNESS_RESEARCH_MCP','1')
    monkeypatch.setattr('harness.workers.research_workflow_job.Settings',lambda **kw:offline)
    monkeypatch.setattr('harness.workers.research_workflow_job._close_agent',AsyncMock())
    if mode=='timeout':
        connect=MedicalMCPConnection.connect
        async def fast_timeout(self):
            await connect(self)
            self.tool.timeout_seconds=.2
        monkeypatch.setattr(MedicalMCPConnection,'connect',fast_timeout)
    if mode=='conflict':
        from harness.workers.agent_worker import _build_agent
        def conflict(*args,**kwargs):
            agent=_build_agent(*args,**kwargs)
            agent._tool_registry.register(PubMedSearchTool())
            return agent
        monkeypatch.setattr('harness.workers.research_workflow_job._build_agent',conflict)
    def trace(**kw):
        recorder=TraceRecorder('unused',tmp_path/'traces'); recorder._client=redis_client
        return recorder
    monkeypatch.setattr('harness.observability.trace_recorder.TraceRecorder.create',trace)
    plan=build_research_review_plan(mode='pubmed',include_analysis=True)
    for st in plan.subtasks: st.metadata.update(query='mock',max_results=1)
    wf=WorkflowRecord(workflow_id=plan.plan_id,tenant_id='offline-test',mode='pubmed',include_analysis=True,
        request_hash='unit',rq_job_id='mcp-unit',queue='unit',created_at=datetime.now(UTC),updated_at=datetime.now(UTC),
        plan_id=plan.plan_id,plan=asdict(plan),subtasks={n:{'status':'pending','run_id':None} for n in ('research','review','analysis')})
    key=workflow_key(wf.tenant_id,wf.workflow_id)
    await redis_client.set(key,wf.model_dump_json())
    calls=[]
    async def complete(messages,**kw):
        if kw.get('tools'):
            assert len(kw['tools'])==1 and kw['tools'][0]['name']=='pubmed_evidence'
            assert kw['tools'][0]['input_schema']['additionalProperties'] is False
            calls.append('select')
            tc=ToolCall(id='search',name='forbidden' if mode=='invalid_name' else 'pubmed_evidence',
                args={'query':'mock','tenant_id':'other'} if mode=='invalid_args' else {'query':'mock','max_results':1})
            return LLMResponse(content='',tool_calls=[tc,tc] if mode=='duplicate' else [tc])
        if 'You are the Research Agent.' in kw['system']:
            calls.append('research')
            assert any(m['role']=='tool' for m in messages)
            payload=json.loads(messages[-1]['content'])
            assert payload['evidence']['documents']==[DOC]
            saved=WorkflowRecord.model_validate_json(await redis_client.get(key))
            bundle=await EvidenceStore(redis_client).load_bundle(tenant_id=wf.tenant_id,workflow_id=wf.workflow_id,reference=saved.evidence_reference)
            assert bundle.documents==[DOC]
            output={'analyses':[dict(pmid='1',title=DOC['title'],quote=DOC['abstract'],conclusion='Limited evidence.')]}
        elif 'You are the Review Agent.' in kw['system']:
            calls.append('review')
            output=dict(assessment='Checked',blocking_issues=[],non_blocking_notes=[],needs_clarification=[],reviewed_pmids=['1'])
        else:
            calls.append('analysis')
            output=dict(research_question='mock',search_source='pubmed',evidence_scope='metadata_and_abstracts',included_pmids=['1'],
                evidence_summary=[dict(text='Limited evidence.',pmids=['1'])],supported_findings=[],uncertain_findings=[],disputed_findings=[],
                limitations=['Abstract only.'],references=[dict(pmid='1',title=DOC['title'],doi=None)],conclusion='Limited evidence.')
        return LLMResponse(content=json.dumps(output),input_tokens=10,output_tokens=10,provider='mock',model='mock')
    def router(cfg):
        r=LLMRouter(); r.register(SimpleNamespace(provider_name='mock',model='mock',complete=complete,health_check=AsyncMock(return_value=True)))
        return r
    monkeypatch.setattr('harness.llm.factory.build_router',router)
    if mode=='ok':
        await _execute_workflow(wf.workflow_id,wf.tenant_id,wf.rq_job_id)
    else:
        with pytest.raises(RuntimeError):
            await _execute_workflow(wf.workflow_id,wf.tenant_id,wf.rq_job_id)
    saved=WorkflowRecord.model_validate_json(await redis_client.get(key))
    state=saved.evidence_progress['research_mcp']
    assert state['lifecycle']==['connected','disconnected']
    if mode!='ok':
        executed=mode in {'error','timeout','disconnect'}
        assert saved.status=='failed' and saved.evidence_reference is None
        assert saved.review_run_id is None and saved.analysis_run_id is None
        assert state['executions']==int(executed) and state['failures']==int(executed)
        assert calls==([] if mode=='conflict' else ['select'])
        if executed:
            assert state['error']=={'error':'MCP_SERVICE_ERROR','timeout':'MCP_TIMEOUT','disconnect':'MCP_TRANSPORT_FAILED'}[mode]
        return
    assert saved.status=='completed' and calls==['select','research','review','analysis']
    assert (state['discovered_tools'],state['executions'],state['successes'],state['failures'])==(1,1,1,0)
    assert state['lifecycle']==['connected','disconnected']
    assert len({saved.research_run_id,saved.review_run_id,saved.analysis_run_id})==3
    for child in saved.subtasks.values():
        assert child['status']=='completed'
        assert await redis_client.zcard('harness:trace:'+child['run_id'])>0
    events=await redis_client.xrange('harness:events:'+saved.research_run_id)
    assert any(f['event_type']=='tool_call' for _,f in events)
    assert saved.evidence_progress['research_tool_calling']['model_tool_requests']==1
    print(json.dumps(dict(workflow=saved.workflow_id,status=saved.status,mcp=state)))
