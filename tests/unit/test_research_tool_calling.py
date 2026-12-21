"""Native BaseAgent loop, real registry/store/trace and FakeRedis; no network."""
import copy
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.unit.test_research_workflow import offline
from harness.agents.research_tool_calling import install, enabled
from harness.core.context import AgentContext, LLMResponse, ToolCall, ToolResult
from harness.observability.trace_recorder import TraceRecorder
from harness.orchestrator.evidence import EvidenceStore, EvidenceError
from harness.workers.agent_worker import _build_agent

DOC = dict(pmid="1", doi=None, title="Mock trial", abstract="Limited sample.", authors=[],
           journal="Mock", publication_date="2024", publication_types=[],
           pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/", source="pubmed",
           retrieved_at="2026-10-13T00:00:00+00:00")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["ok", "none", "name", "args", "scope", "duplicate", "search", "forged", "repeat"])
async def test_native_loop(offline, monkeypatch, redis_client, tmp_path, case):
    monkeypatch.setattr("socket.socket.connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network forbidden")))
    calls, progress, refs = [], {}, []
    search = SimpleNamespace(execute=AsyncMock(return_value=ToolResult(data={
        "status": "ok", "records": [DOC], "pmids": ["1"], "missing_pmids": []})))
    if case == "search":
        search.execute.return_value = ToolResult(data=None, error="mock failure")
    async def complete(**kw):
        calls.append(kw)
        if len(calls) == 1:
            assert kw['tools'][0]['name'] == 'pubmed_evidence'
            schema = kw['tools'][0]['input_schema']['properties']['max_results']
            assert schema['minimum'] <= schema['default'] <= schema['maximum']
            assert schema['default'] == schema['maximum'] == 1
            from harness.llm.openai_provider import OpenAIProvider
            converted = OpenAIProvider._to_openai_tool(kw['tools'][0])
            assert converted['function']['parameters']['properties']['max_results'] == schema
            args = {'query': 'mock', 'max_results': 1}
            if case == 'args': args['max_results'] = 2  # globally valid, exceeds this workflow's cap
            if case == 'scope': args['tenant_id'] = 'other'
            tc = ToolCall(id='search', name='run_python' if case == 'name' else 'pubmed_evidence', args=args)
            return LLMResponse(content='{"evidence_reference":"forged"}', tool_calls=[] if case in {'none','forged'} else [tc,tc] if case=='duplicate' else [tc], input_tokens=5, output_tokens=5)
        assert refs and kw['tools'] is None
        assert any(m['role']=='tool' for m in kw['messages'])
        payload=json.loads(kw['messages'][-1]['content'])
        assert payload['evidence']['documents']==[DOC]
        return LLMResponse(content=json.dumps({'analyses':[dict(pmid='1',title=DOC['title'],quote=DOC['abstract'],conclusion='Limited evidence.')]}),
            tool_calls=[ToolCall(id='again',name='pubmed_evidence',args={'query':'again'})] if case=='repeat' else [], input_tokens=10,output_tokens=10)
    monkeypatch.setattr('harness.llm.factory.build_router', lambda cfg: SimpleNamespace(complete=complete))
    agent=_build_agent('research',offline,redis_client=redis_client)
    from harness.safety.pipeline_factory import build_pipeline, get_default_config
    safety = get_default_config('research')
    safety.allowed_tools = ['pubmed_evidence']
    agent._safety_pipeline = build_pipeline('research', safety)
    agent._tool_registry._safety_pipeline = agent._safety_pipeline
    trace=TraceRecorder('unused',tmp_path/'trace'); trace._client=redis_client
    agent._trace_recorder=trace
    async def publish(ref): refs.append(copy.deepcopy(ref))
    async def persist(name,value): progress[name]=copy.deepcopy(value)
    binding=dict(store=EvidenceStore(redis_client),tenant_id='tenant',workflow_id='wf',publish=publish,persist=persist,reference=lambda: refs[-1] if refs else None)
    install(agent,binding,max_results=1,search_tool=search)
    ctx=AgentContext(run_id='research-test',tenant_id='tenant',agent_type='research',task='mock',memory=None,
        workspace_path=tmp_path,max_steps=2,max_tokens=24000,metadata={'workflow_mode':'pubmed','workflow_id':'wf','query':'mock'})
    result=await agent.run(ctx)
    assert result.success == (case=='ok'), result
    stats=progress['research_tool_calling']
    assert stats['tool_executions']==(1 if case in {'ok','search','repeat'} else 0)
    assert search.execute.await_count == stats['tool_executions']
    assert stats['tool_failures']==(1 if case=='search' else 0)
    assert stats['model_tool_requests'] == (0 if case in {'none','forged'} else 2 if case in {'duplicate','repeat'} else 1)
    assert len(calls)==(2 if case in {'ok','repeat'} else 1)
    if case=='ok':
        assert result.tool_calls==1 and stats['model_tool_requests']==1
        spans=await redis_client.zrange('harness:trace:research-test',0,-1)
        records=[await redis_client.hgetall('harness:span:'+sid) for sid in spans]
        assert any('tool:research' in str(r) for r in records)
        events=await redis_client.xrange('harness:events:research-test')
        assert any(fields['event_type']=='tool_call' for _, fields in events)
        # Feed the actual Research result to unchanged Review, then Analysis.
        research=json.loads(result.output)
        async def review_llm(**kw):
            return LLMResponse(content=json.dumps(dict(assessment='Checked',blocking_issues=[],non_blocking_notes=[],needs_clarification=[],reviewed_pmids=['1'])))
        review=_build_agent('review',offline,redis_client=redis_client)
        review._llm_router=SimpleNamespace(complete=review_llm); review._pubmed_binding=binding
        rctx=replace(ctx, run_id='review-test',agent_type='review',step_count=0,token_count=0,
            metadata={**ctx.metadata,'evidence_reference':refs[-1],'research_output':result.output})
        reviewed=await review.run(rctx)
        assert reviewed.success, reviewed
        report=dict(research_question='mock',search_source='pubmed',evidence_scope='metadata_and_abstracts',included_pmids=['1'],
            evidence_summary=[dict(text='Limited evidence.',pmids=['1'])],supported_findings=[],uncertain_findings=[],disputed_findings=[],
            limitations=['Abstract only.'],references=[dict(pmid='1',title=DOC['title'],doi=None)],conclusion='Limited evidence.')
        analysis=_build_agent('analysis',offline,redis_client=redis_client)
        analysis._pubmed_binding=binding
        analysis._llm_router=SimpleNamespace(complete=AsyncMock(return_value=LLMResponse(content=json.dumps(report))))
        actx=replace(ctx,run_id='analysis-test',agent_type='analysis',step_count=0,token_count=0,
            metadata={**rctx.metadata,'review_output':reviewed.output,'review_progress':progress['review']})
        analyzed=await analysis.run(actx)
        assert analyzed.success, analyzed


def test_default_and_conflict(monkeypatch):
    monkeypatch.delenv('HARNESS_RESEARCH_TOOL_CALLING',raising=False)
    assert not enabled()
    agent=SimpleNamespace(_tool_registry=SimpleNamespace(list_tools=lambda:['existing']))
    with pytest.raises(EvidenceError,match='TOOL_REGISTRY_NOT_EMPTY'):
        install(agent,{})


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['legacy', 'enabled', 'retry', 'bad_quote', 'storage'])
async def test_production_job(offline, monkeypatch, redis_client, tmp_path, mode):
    """Execute the actual async Job and Scheduler, not an RQ-consumption claim."""
    from dataclasses import asdict
    from datetime import UTC, datetime
    from harness.agents.research_workflow import build_research_review_plan
    from harness.core.errors import LLMError, FailureClass
    from harness.llm.router import LLMRouter
    from harness.orchestrator.research_workflow import WorkflowRecord, workflow_key
    from harness.workers.research_workflow_job import _execute_workflow

    monkeypatch.setattr('socket.socket.connect', lambda *a, **k: (_ for _ in ()).throw(AssertionError('network forbidden')))
    monkeypatch.setenv('HARNESS_RESEARCH_TOOL_CALLING', '0' if mode=='legacy' else '1')
    monkeypatch.setattr('harness.workers.research_workflow_job.Settings', lambda **kw: offline)
    monkeypatch.setattr('harness.workers.research_workflow_job._close_agent', AsyncMock())
    def trace_factory(**kw):
        trace = TraceRecorder('unused', tmp_path/'traces')
        trace._client = redis_client
        return trace
    monkeypatch.setattr('harness.observability.trace_recorder.TraceRecorder.create', trace_factory)
    # Remove retry delays only in the test; the production guard still rejects resends.
    monkeypatch.setattr('harness.llm.router._BACKOFF_DELAYS', (0, 0, 0))
    plan = build_research_review_plan(mode='pubmed', include_analysis=True)
    for st in plan.subtasks:
        st.metadata.update(query='mock', max_results=1)
    wf = WorkflowRecord(workflow_id=plan.plan_id, tenant_id='offline-test',mode='pubmed',include_analysis=True,
        request_hash='unit',rq_job_id='unit-job',queue='unit',created_at=datetime.now(UTC),updated_at=datetime.now(UTC),
        plan_id=plan.plan_id,plan=asdict(plan),subtasks={n:{'status':'pending','run_id':None} for n in ('research','review','analysis')})
    key=workflow_key(wf.tenant_id,wf.workflow_id)
    await redis_client.set(key,wf.model_dump_json())
    search_calls=[]
    async def search(self,ctx,args):
        search_calls.append(args)
        return ToolResult(data={'status':'ok','records':[DOC],'pmids':['1'],'missing_pmids':[]})
    monkeypatch.setattr('harness.tools.pubmed.PubMedSearchTool.execute',search)
    if mode=='storage':
        monkeypatch.setattr(EvidenceStore,'save_bundle',AsyncMock(side_effect=EvidenceError('STORAGE_UNAVAILABLE')))
    calls=[]
    async def complete(messages,**kw):
        if kw.get('tools'):
            calls.append('select')
            if mode=='retry':
                raise LLMError('mock timeout',failure_class=FailureClass.LLM_TIMEOUT)
            return LLMResponse(content='',tool_calls=[ToolCall(id='pubmed-1',name='pubmed_evidence',args={'query':'mock','max_results':1})],input_tokens=5,output_tokens=5)
        data=json.loads(messages[-1]['content'])
        if 'You are the Research Agent.' in kw['system']:
            calls.append('research')
            assert data['evidence']['documents']==[DOC]
            if mode!='legacy': assert any(m['role']=='tool' for m in messages)
            output={'analyses':[dict(pmid='1',title=DOC['title'],quote='invented' if mode=='bad_quote' else DOC['abstract'],conclusion='Limited evidence.')]}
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
        r=LLMRouter()
        r.register(SimpleNamespace(provider_name='mock',model='mock',complete=complete,health_check=AsyncMock(return_value=True)))
        return r
    monkeypatch.setattr('harness.llm.factory.build_router',router)
    if mode in {'legacy','enabled'}:
        await _execute_workflow(wf.workflow_id,wf.tenant_id,wf.rq_job_id)
    else:
        with pytest.raises(RuntimeError):
            await _execute_workflow(wf.workflow_id,wf.tenant_id,wf.rq_job_id)
    saved=WorkflowRecord.model_validate_json(await redis_client.get(key))
    if mode in {'legacy','enabled'}:
        assert saved.status=='completed'
        assert calls==(['select'] if mode=='enabled' else [])+['research','review','analysis']
        assert len(search_calls)==1
        assert len({saved.research_run_id,saved.review_run_id,saved.analysis_run_id})==3
        run=json.loads(await redis_client.get('harness:run:'+saved.research_run_id))
        assert run['result']['tool_calls']==(1 if mode=='enabled' else 0)
        assert run['result']['tokens']==(30 if mode=='enabled' else 20)
        for child in saved.subtasks.values():
            assert child['status']=='completed'
            assert await redis_client.zcard('harness:trace:'+child['run_id'])>0
            assert await redis_client.xlen('harness:events:'+child['run_id'])>0
        if mode=='legacy': assert 'research_tool_calling' not in saved.evidence_progress
        else:
            stats=saved.evidence_progress['research_tool_calling']
            assert (stats['generations'],stats['model_tool_requests'],stats['tool_executions'],stats['tool_successes'],stats['tool_failures'])==(2,1,1,1,0)
    elif mode=='retry':
        assert calls==['select'] and saved.status=='interrupted'
        assert saved.evidence_progress['provider_attempts']['research']==1
        assert saved.review_run_id is None and not search_calls
    elif mode=='bad_quote':
        assert calls==['select','research'] and saved.status=='failed'
        assert saved.evidence_progress['research']['error']=='CITATION_MISMATCH'
        assert saved.review_run_id is None
        assert saved.analysis_run_id is None
    else:
        assert calls==['select'] and saved.status=='failed' and saved.evidence_reference is None
        assert saved.evidence_progress['research_tool_calling']['tool_failures']==1
