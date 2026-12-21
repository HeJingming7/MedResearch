"""B12 offline acceptance: real projections, FakeRedis, no external calls."""
import json
import hashlib
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tests.unit.test_medical_approval import setup_release, OWNER, APPROVER
from harness.orchestrator.medical_approval import ReleaseError, release_key
from harness.orchestrator.medical_report_export import MedicalReportExport
from harness.orchestrator.medical_observability import observe
from harness.orchestrator.research_workflow import workflow_key
from harness.orchestrator.evidence import EvidenceStore
from harness.observability.sse import stream, cursor
from harness.observability.trace_recorder import TraceRecorder
from harness.observability.trace_schema import SpanKind, SpanStatus
from harness.core.context import AgentContext, StepEvent

pytestmark = pytest.mark.asyncio
SENTINEL = 'Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig API_KEY_SENTINEL Authorization: secret'


async def approved(setup):
    r, manager, wf = setup
    request = await manager.request_release(OWNER, 'w')
    rid = request['approval']['request_id']
    await manager.decide(APPROVER, 'w', rid, 'approved')
    return rid


@pytest.mark.parametrize('format', ['json', 'markdown'])
async def test_export_hash_and_no_business_writes(setup_release, tmp_path, format):
    r,m,w = setup_release
    rid = await approved(setup_release)
    keys = [workflow_key('t','w'), EvidenceStore.key('t','w'), release_key('t','w',rid)]
    before = await r.mget(keys)
    store = MedicalReportExport(r, tmp_path)
    meta = await store.create(APPROVER,'w',rid,format)
    data, fmt = await store.download(APPROVER,'w',meta['artifact_id'])
    assert fmt == format and hashlib.sha256(data).hexdigest() == meta['file_sha256']
    assert b'not medical expert validation' in data
    assert await r.mget(keys) == before
    assert await r.ttl(store.key('t',meta['artifact_id'])) > 0


async def test_unapproved_and_role_refused(setup_release,tmp_path):
    r,m,w = setup_release
    rid = (await m.request_release(OWNER,'w'))['approval']['request_id']
    store = MedicalReportExport(r,tmp_path)
    with pytest.raises(ReleaseError,match='NOT_APPROVED'):
        await store.create(APPROVER,'w',rid,'json')
    await m.decide(APPROVER,'w',rid,'approved')
    with pytest.raises(ReleaseError,match='APPROVER_REQUIRED'):
        await store.create(OWNER,'w',rid,'json')


@pytest.mark.parametrize('change',['report','evidence','expiry','rejected','file','metadata','tenant','id','traversal'])
async def test_artifact_revalidation(setup_release,tmp_path,change):
    r,m,w = setup_release
    rid=await approved(setup_release)
    store=MedicalReportExport(r,tmp_path)
    meta=await store.create(APPROVER,'w',rid,'json')
    actor=APPROVER; aid=meta['artifact_id']
    if change=='report':
        w.result['report']['conclusion']='Different'
        await r.set(workflow_key('t','w'),w.model_dump_json())
    elif change=='evidence': await r.delete(EvidenceStore.key('t','w'))
    elif change in ('expiry','rejected'):
        key=release_key('t','w',rid); item=json.loads(await r.get(key))
        if change=='expiry': item['approval']['expires_at']=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
        else: item['approval']['status']='rejected'; item['permission']=None
        await r.set(key,json.dumps(item))
    elif change=='file': store.path(aid).write_text('tampered')
    elif change=='metadata': await r.set(store.key('t',aid),'{}')
    elif change=='tenant': actor=dict(APPROVER,tenant_id='other')
    elif change=='id': aid='0'*32
    else: aid='../secret'
    before=await r.get(release_key('t','w',rid))
    with pytest.raises(ReleaseError): await store.download(actor,'w',aid)
    assert await r.get(release_key('t','w',rid))==before


async def test_observe_associations_and_restrictions(setup_release):
    r,m,w=setup_release
    from harness.orchestrator.runner import RunRecord
    now=datetime.now(timezone.utc)
    spans=[]
    for name in ('research','review','analysis'):
        rid=name+'-run';setattr(w,name+'_run_id',rid)
        record=RunRecord(run_id=rid,tenant_id='t',agent_type=name,task=SENTINEL,status='completed',
            created_at=now,metadata={'workflow_id':'w','prompt':SENTINEL})
        await r.set('harness:run:'+rid,record.to_json())
    await r.set(workflow_key('t','w'),w.model_dump_json())
    trace=SimpleNamespace(trace_id='trace',span_count=1,status=SpanStatus.OK,
        total_input_tokens=2,total_output_tokens=3)
    async def get_trace(rid):
        return SimpleNamespace(**trace.__dict__,spans=[SimpleNamespace(run_id=rid,tenant_id='t')])
    out=await observe(r,SimpleNamespace(get_trace=get_trace),'t','w')
    assert out['consistency']=='consistent'
    assert all(a['trace']['span_count']==1 for a in out['agents'])
    assert out['release']['availability']=='restricted'
    assert SENTINEL not in json.dumps(out)
    assert 'report' not in out and out['evidence']['auxiliary_pdf_memory_status']=='unreviewed'
    with pytest.raises(ReleaseError): await observe(r,None,'other','w')
    record.status='failed';await r.set('harness:run:'+record.run_id,record.to_json())
    assert (await observe(r,None,'t','w'))['consistency']=='inconsistent'


async def test_missing_telemetry_and_recovery_uncertain(setup_release):
    r,m,w=setup_release
    from harness.orchestrator.medical_recovery import initial_checkpoint,seal,checkpoint_key
    cp=initial_checkpoint(w);cp['operations']={'x':dict(state='uncertain',result=SENTINEL)}
    cp['recovery_status']='UNCERTAIN'
    key=checkpoint_key('t','w');await r.set(key,seal(cp));before=await r.get(key)
    out=await observe(r,None,'t','w')
    assert out['recovery']['status']=='UNCERTAIN' and out['consistency']=='inconsistent'
    assert all(a['trace']['availability']=='unavailable' for a in out['agents'])
    assert await r.get(key)==before and SENTINEL not in json.dumps(out)


async def test_controls_read_only_projection(setup_release):
    r,m,w=setup_release
    from tests.unit.test_medical_call_controls import control
    c=control(r,tenant='t',workflow='w',requests=1)
    w.call_controls=c.config;await r.set(workflow_key('t','w'),w.model_dump_json())
    await c.execute('model:mock','one',AsyncMock(return_value='ok'))
    from harness.orchestrator.medical_call_controls import ControlDenied
    with pytest.raises(ControlDenied):await c.execute('model:mock','two',AsyncMock())
    before=await r.get(c.key('model:mock'))
    out=await observe(r,None,'t','w')
    assert out['controls']['resources'][0]['operations']=={'completed':1,'not_sent':1}
    assert out['controls']['resources'][0]['send_boundary_count']==1
    assert out['controls']['resources'][0]['denial_reasons']=={'RATE_LIMITED':1}
    assert await r.get(c.key('model:mock'))==before


@pytest.mark.parametrize('event', ['run_started', 'llm_call', 'tool_call', 'run_finished'])
async def test_local_run_log_allowlist(tmp_path, monkeypatch, event):
    from harness.agents import base
    monkeypatch.setattr(base, '_LOG_DIR', tmp_path)
    run_id = 'a' * 32
    base._append_run_log(run_id, dict(event=event, agent_type='research',
        task=SENTINEL, args={'Authorization': SENTINEL}, response_preview=SENTINEL,
        output_preview=SENTINEL, error=SENTINEL, input_tokens=12, output_tokens=7))
    raw = (tmp_path / 'runs' / (run_id + '.jsonl')).read_text(encoding='utf-8')
    entry = json.loads(raw)
    assert SENTINEL not in raw
    assert not {'task', 'args', 'response_preview', 'output_preview'} & entry.keys()
    assert entry['event'] == event and entry['run_id'] == run_id
    assert entry['input_tokens'] == 12 and entry['output_tokens'] == 7
    assert entry['error_code'] == 'EXECUTION_ERROR'


@pytest.mark.parametrize('resume,expected',[('0-0',['1-0','2-0']),('1-0',['2-0']),('2-0',[])])
async def test_sse_resume_and_interrupted(redis_client,resume,expected):
    r=redis_client
    for n in (1,2):await r.xadd('harness:events:r',{'event_type':'llm_call','payload':json.dumps({'input_tokens':n,'prompt':SENTINEL})},id=f'{n}-0')
    await r.set('harness:run:r',json.dumps({'status':'interrupted'}))
    text=''.join([x async for x in stream(r,'r',None,2,resume)])
    assert [line[4:] for line in text.splitlines() if line.startswith('id: ')]==expected
    assert 'interrupted' in text and SENTINEL not in text


async def test_sse_gap_failure_cursor(redis_client):
    r=redis_client
    await r.xadd('harness:events:r',{'event_type':'failed','payload':'{}'},id='5-0')
    await r.set('harness:run:r',json.dumps({'status':'failed'}))
    assert 'history_gap' in ''.join([x async for x in stream(r,'r',None,2,'1-0')])
    from fastapi import HTTPException
    with pytest.raises(HTTPException):cursor('bad\nheader')
    r.xrange=AsyncMock(side_effect=RuntimeError(SENTINEL))
    text=''.join([x async for x in stream(r,'r',None,2,'0-0')])
    assert 'unavailable' in text and 'completed' not in text and SENTINEL not in text


async def test_trace_and_sink_remove_free_text(redis_client,tmp_path):
    r=redis_client
    rec=TraceRecorder('redis://unused',tmp_path);rec._client=r
    ctx=AgentContext(run_id='a'*32,tenant_id='t',agent_type='research',task=SENTINEL,memory=None,
        workspace_path=tmp_path,metadata={'workflow_id':'b'*32,'recovery_epoch':2,'Authorization':SENTINEL})
    sid=await rec.start_span(ctx.run_id,SpanKind.LLM,SENTINEL,ctx,input_preview=SENTINEL,metadata={'secret':SENTINEL})
    await rec.end_span(ctx.run_id,sid,SpanStatus.ERROR,output_preview=SENTINEL,error=SENTINEL)
    view=await rec.get_trace(ctx.run_id)
    assert SENTINEL not in json.dumps(view.to_dict()) and view.status==SpanStatus.ERROR
    assert SENTINEL not in (tmp_path/'runs'/ctx.run_id/'trace.jsonl').read_text()
    assert view.spans[0].metadata['recovery_epoch']==2
    from harness.workers.agent_worker import _RedisStreamEventSink
    await _RedisStreamEventSink(r).publish(StepEvent.started(ctx))
    assert SENTINEL not in str(await r.xrange('harness:events:'+ctx.run_id))


async def test_llm_span_exception_status():
    from harness.agents.base import BaseAgent
    agent=SimpleNamespace(_start_trace_span=AsyncMock(return_value='span'),_step_tracer=None,
                          _end_trace_span=AsyncMock())
    with pytest.raises(ValueError):
        async with BaseAgent._llm_span(agent,SimpleNamespace()):raise ValueError(SENTINEL)
    assert agent._end_trace_span.call_args.args[-1]==SpanStatus.ERROR


async def test_http_routes_export_observe_and_resume(setup_release,tmp_path,monkeypatch):
    import httpx
    from fastapi import FastAPI
    from harness.api.deps import get_redis,get_current_tenant,get_optional_release_principal,get_release_principal
    from harness.api.routes import research_workflows,medical_approvals,runs,steps
    r,m,w=setup_release
    app=FastAPI()
    app.include_router(research_workflows.router,prefix='/research-workflows')
    app.include_router(medical_approvals.router)
    app.include_router(runs.router,prefix='/runs');app.include_router(steps.router,prefix='/runs')
    app.dependency_overrides[get_redis]=lambda:r
    app.dependency_overrides[get_current_tenant]=lambda:'t'
    app.dependency_overrides[get_optional_release_principal]=lambda:APPROVER
    app.dependency_overrides[get_release_principal]=lambda:APPROVER
    monkeypatch.setenv('HARNESS_MEDICAL_ARTIFACT_ROOT',str(tmp_path))
    from harness.orchestrator.runner import RunRecord
    rec=RunRecord(run_id='a',tenant_id='t',agent_type='analysis',task=SENTINEL,status='interrupted',
                  created_at=datetime.now(timezone.utc),metadata={'workflow_id':'w'})
    await r.set('harness:run:a',rec.to_json())
    for n in (1,2):await r.xadd('harness:events:a',{'event_type':'llm_call','payload':'{}'},id=f'{n}-0')
    rid=(await m.request_release(OWNER,'w'))['approval']['request_id']
    path=f'/research-workflows/w/releases/{rid}/artifacts'
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://local') as client:
        assert (await client.post(path,json={'format':'json'})).status_code==409
        await m.decide(APPROVER,'w',rid,'approved')
        exported=await client.post(path,json={'format':'json'})
        assert exported.status_code==201
        aid=exported.json()['artifact_id']
        download=await client.get('/research-workflows/w/artifacts/'+aid)
        assert download.status_code==200 and download.headers['cache-control']=='no-store'
        assert hashlib.sha256(download.content).hexdigest()==exported.json()['file_sha256']
        obs=await client.get('/research-workflows/w/observability')
        assert obs.status_code==200 and 'actor_id' not in obs.text and SENTINEL not in obs.text
        assert obs.json()['release']['versions'][0]['version_matches_current'] is True
        w.result['report']['conclusion']='A changed report version'
        await r.set(workflow_key('t','w'),w.model_dump_json())
        changed=await client.get('/research-workflows/w/observability')
        assert changed.json()['release']['versions'][0]['version_matches_current'] is False
        for endpoint in ('stream','steps'):
            response=await client.get('/runs/a/'+endpoint,headers={'Last-Event-ID':'1-0'})
            assert response.status_code==200 and 'id: 2-0' in response.text and 'id: 1-0' not in response.text
            assert 'interrupted' in response.text
            assert (await client.get('/runs/a/'+endpoint,headers={'Last-Event-ID':'bad'})).status_code==400
        app.dependency_overrides[get_release_principal]=lambda:dict(APPROVER,tenant_id='other')
        assert (await client.get('/research-workflows/w/artifacts/'+aid)).status_code==404
        app.dependency_overrides[get_current_tenant]=lambda:'other'
        app.dependency_overrides[get_optional_release_principal]=lambda:None
        assert (await client.get('/research-workflows/w/observability')).status_code==404
        assert (await client.get('/runs/a/stream')).status_code==403


async def test_reuse_observation_never_changes_recovery(setup_release):
    from harness.orchestrator.medical_observability import record_reuse
    r,m,w=setup_release
    key=workflow_key('t','w');before=await r.get(key)
    await record_reuse(r,w,SimpleNamespace(run_id='a',agent_type='analysis'))
    assert await r.get(key)==before
    r.sadd=AsyncMock(side_effect=RuntimeError(SENTINEL))
    await record_reuse(r,w,SimpleNamespace(run_id='a',agent_type='analysis'))


async def test_trace_unavailable_does_not_suppress_error():
    from harness.agents.base import BaseAgent
    agent=SimpleNamespace(_start_trace_span=AsyncMock(return_value=None),_step_tracer=None,
                          _end_trace_span=AsyncMock())
    with pytest.raises(TimeoutError):
        async with BaseAgent._llm_span(agent,SimpleNamespace()):raise TimeoutError()


async def test_cache_projection_hides_payload(setup_release):
    r,m,w=setup_release
    w.evidence_progress['research']['cache']=[dict(state='cache_reused',response=SENTINEL,key=SENTINEL)]
    await r.set(workflow_key('t','w'),w.model_dump_json());before=await r.get(workflow_key('t','w'))
    result=await observe(r,None,'t','w')
    assert result['cache']==dict(reused=1,validated_writes=0)
    assert SENTINEL not in json.dumps(result) and await r.get(workflow_key('t','w'))==before
