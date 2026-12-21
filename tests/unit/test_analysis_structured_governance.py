"""Analysis production Worker path, fixed Mock responses and isolated FakeRedis."""
import asyncio
import json
from unittest.mock import AsyncMock
import pytest
from tests.unit.test_medical_recovery import setup, offline
from tests.unit.test_structured_output_governance import POLICY, REQUEST
from harness.orchestrator.medical_recovery import seal, initial_checkpoint, decode, MedicalRecovery
from harness.agents.medical_structured_output import MedicalStructuredOutputHandler, analysis_regeneration_allowed
from harness.agents.analysis_agent import ResearchReport

async def configure(state, monkeypatch, **policy):
    from harness.orchestrator.medical_call_controls import configuration
    monkeypatch.setenv('HARNESS_ANALYSIS_STRUCTURED_OUTPUT','1')
    monkeypatch.setenv('HARNESS_ANALYSIS_STRUCTURED_REGENERATION','1')
    monkeypatch.setenv('HARNESS_ANALYSIS_REGEN_BUDGET',json.dumps({**POLICY, **policy}))
    monkeypatch.setenv('HARNESS_MEDICAL_CALL_CONTROLS','1')
    state.wf.call_controls=configuration()
    await state.redis.set(state.wk,state.wf.model_dump_json())
    await state.redis.set(state.ck,seal(initial_checkpoint(state.wf)))

@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['valid','fence','prose','trailing','regenerate','invalid_again','schema','type','extra','pmid','title','doi','question','unknown_prose','missing_limitations','duplicate','multiple','nan','timeout','second_schema','second_pmid','second_tools','second_timeout','budget','missing_usage','over_usage'])
async def test_analysis_worker(setup,monkeypatch,fault):
    import harness.llm.factory as factory
    from harness.core.context import ToolCall
    await configure(setup,monkeypatch,**({'extra_nusd':1} if fault=='budget' else {}))
    original=factory.build_router
    calls=[]
    def build(cfg):
        router=original(cfg);p=router._config.providers[0].provider;complete=p.complete
        async def send(messages,**kw):
            response=await complete(messages,**kw)
            if 'You are the Analysis Agent.' not in kw['system']:return response
            calls.append((messages,kw))
            n=len(calls)
            if fault in {'regenerate','invalid_again','second_schema','second_pmid','second_tools','second_timeout','budget','missing_usage','over_usage'} and n==1:
                response.content='not JSON'
            elif fault=='invalid_again':response.content='not JSON'
            elif fault in {'schema','second_schema'}:
                data=json.loads(response.content);data.pop('conclusion');response.content=json.dumps(data)
            elif fault=='type':
                data=json.loads(response.content);data['conclusion']=42;response.content=json.dumps(data)
            elif fault=='extra':
                data=json.loads(response.content);data['invented']=True;response.content=json.dumps(data)
            elif fault in {'pmid','second_pmid'}:response.content=response.content.replace('"1"','"999"')
            elif fault in {'title','doi','question','unknown_prose','missing_limitations'}:
                data=json.loads(response.content)
                if fault in {'title','doi'}:data['references'][0][fault]='wrong'
                if fault=='question':data['research_question']='wrong'
                if fault=='unknown_prose':data['conclusion']='PMID 999 supports this.'
                if fault=='missing_limitations':data['limitations']=[' ']
                response.content=json.dumps(data)
            elif fault=='fence':response.content='```json\n'+response.content+'\n```'
            elif fault=='prose':response.content='Result follows. '+response.content+' End.'
            elif fault=='trailing':response.content=response.content[:-1]+',}'
            elif fault=='duplicate':response.content='{"conclusion":"x",'+response.content[1:]
            elif fault=='multiple':response.content+=' {}'
            elif fault=='nan':response.content=response.content.replace('"conclusion": "Limited evidence."','"conclusion": NaN')
            elif fault in {'timeout','second_timeout'}:raise TimeoutError('synthetic loss')
            elif fault=='second_tools':response.tool_calls=[ToolCall('bad','pubmed_evidence',{})]
            elif fault=='missing_usage':response.input_tokens=response.output_tokens=0
            elif fault=='over_usage':response.input_tokens=100001
            return response
        p.complete=send;return router
    monkeypatch.setattr(factory,'build_router',build)
    success=fault in {'valid','fence','prose','trailing','regenerate','missing_usage'}
    if success:await setup.run()
    else:
        with pytest.raises(RuntimeError):await setup.run()
    wf=await setup.read();cp=decode(await setup.redis.get(setup.ck),wf.tenant_id,wf.workflow_id)
    extra=fault in {'regenerate','invalid_again','second_schema','second_pmid','second_tools','second_timeout','missing_usage','over_usage'}
    assert len(calls)==(2 if extra else 1)
    assert len(setup.searches)==1
    assert (wf.status=='completed')==success
    if extra:
        grant=cp['analysis_regeneration'];assert grant['operation_id']!=grant['parent_operation_id']
        assert grant['stage_id']=='ordinary'
        assert calls[1][0][0]==calls[0][0][0]
        assert calls[1][1]['tools'] is None
    if success:
        before=len(setup.calls)
        await setup.run(resume=True)
        assert len(setup.calls)==before
        if fault=='regenerate':assert wf.evidence_progress['analysis']['input_tokens']==20
    if fault in {'timeout','second_timeout'}:assert cp['recovery_status']=='UNCERTAIN'
    if fault=='budget':assert cp['analysis_regeneration']['state']=='NOT_ADMITTED'

@pytest.mark.parametrize('raw,allowed', [('not json',True),('{"a":}',True),('{}',False),('{"a":NaN}',False),('{} {}',False),('{"a":1,"a":2}',False)])
def test_syntax_only_policy(raw,allowed):
    outcome=MedicalStructuredOutputHandler(enabled=True).process(raw,ResearchReport,attempt_id='offline')
    assert analysis_regeneration_allowed(outcome)==allowed

@pytest.mark.asyncio
async def test_independent_allowances_shared_money(setup,monkeypatch):
    from tests.unit.test_structured_output_governance import prepare
    from harness.orchestrator.review_regeneration import ReviewRegenerationGovernance
    from harness.core.context import LLMResponse
    from harness.orchestrator.medical_recovery import digest
    review,rec,parent=await prepare(setup,monkeypatch)
    n=await review.allocate('analysis')
    await rec.call('analysis','model',n,REQUEST,AsyncMock(return_value=LLMResponse(content='bad',input_tokens=1,output_tokens=1)))
    analysis=ReviewRegenerationGovernance(rec,POLICY,agent_type='analysis')
    a_parent=digest([rec.workflow.workflow_id,'analysis','model',n])
    results=await asyncio.gather(*(analysis.claim(a_parent,i+1,REQUEST,'hash',stage_id=f'map:{i+1}',evidence_bundle_id='test') for i in range(3)),return_exceptions=True)
    assert sum(isinstance(r,dict) for r in results)==1
    await review.claim(parent,1,REQUEST,'hash')
    data=await rec.read()
    assert set(('review_regeneration','analysis_regeneration'))<=data.keys()
    assert len(data['model_budget']['entries'])==4

@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['none','map','synthesis','two_maps','map_and_synthesis','local','local_error','map_timeout','second_schema','audit_failure','safety','evidence_changed'])
async def test_analysis_batches(setup,monkeypatch,fault):
    import copy
    import harness.llm.factory as factory
    from harness.core.context import LLMResponse, ToolResult
    from tests.unit.test_research_tool_calling import DOC
    await configure(setup,monkeypatch)
    setup.wf.plan['subtasks'][0]['metadata']['max_results']=12
    await setup.redis.set(setup.wk,setup.wf.model_dump_json())
    await setup.redis.set(setup.ck,seal(initial_checkpoint(setup.wf)))
    docs=[]
    for n in range(1,5):
        d=copy.deepcopy(DOC);d.update(pmid=str(n),pubmed_url=f'https://pubmed.ncbi.nlm.nih.gov/{n}/');docs.append(d)
    async def search(self,ctx,args):
        setup.searches.append(args)
        return ToolResult(data=dict(status='ok',records=docs,pmids=[d['pmid'] for d in docs],missing_pmids=[]))
    monkeypatch.setattr('harness.tools.pubmed.PubMedSearchTool.execute',search)
    original=factory.build_router;stages=[];counts={}
    if fault=='local_error':
        from harness.orchestrator.evidence import EvidenceError
        def reject(*a):raise EvidenceError('ANALYSIS_MAP_COVERAGE')
        monkeypatch.setattr('harness.agents.analysis_batches.aggregate_reports',reject)
    if fault in {'audit_failure','safety'}:
        from harness.workers import research_workflow_job as job
        from types import SimpleNamespace
        build_agent=job._build_agent
        def build_fault(*args,**kw):
            a=build_agent(*args,**kw)
            if a.agent_type=='analysis':
                if fault=='safety':a._safety_pipeline.check_output=AsyncMock(return_value=SimpleNamespace(blocked=True))
            return a
        monkeypatch.setattr(job,'_build_agent',build_fault)
    async def send(messages,**kw):
        p=next(v for m in messages if 'evidence' in (v:=json.loads(m['content'])))
        ds=p['evidence']['documents'];ids=[d['pmid'] for d in ds]
        if 'You are the Research Agent.' in kw['system']:
            setup.calls.append('research');out=dict(analyses=[dict(pmid=d['pmid'],title=d['title'],quote=d['abstract'],conclusion='Limited evidence.') for d in ds])
        elif 'You are the Review Agent.' in kw['system']:
            setup.calls.append('review');out=dict(assessment='Checked',blocking_issues=[],non_blocking_notes=[],needs_clarification=[],reviewed_pmids=ids)
        else:
            setup.calls.append('analysis')
            stage='synthesis' if 'validated_partial_reports' in p else 'map:'+str(1 if ids[0]=='1' else 2)
            stages.append(stage);counts[stage]=counts.get(stage,0)+1
            if fault=='map_timeout' and stage=='map:2':raise TimeoutError('synthetic')
            should_fail=(fault in {'map','map_and_synthesis','two_maps','second_schema','evidence_changed'} and stage=='map:1' or
                         fault in {'synthesis','map_and_synthesis'} and stage=='synthesis' or fault=='two_maps' and stage=='map:2')
            if should_fail and counts[stage]==1:
                if fault=='evidence_changed':
                    from harness.orchestrator.evidence import EvidenceStore
                    key=EvidenceStore.key(setup.wf.tenant_id,setup.wf.workflow_id)
                    raw=await setup.redis.get(key);await setup.redis.set(key,raw.replace(b'Limited',b'Changed'))
                    # Force unreadability, without touching any history.
                    await setup.redis.set(key,'{}')
                return LLMResponse(content='bad JSON',input_tokens=10,output_tokens=10,provider='mock',model='mock')
            text='Limited evidence.' if fault not in {'local','local_error'} else 'Fixed leaf finding. '*1800
            out=dict(research_question='mock',search_source='pubmed',evidence_scope='metadata_and_abstracts',included_pmids=ids,
                evidence_summary=[dict(text=text,pmids=ids)],supported_findings=[],uncertain_findings=[dict(text='Uncertain',pmids=ids)],disputed_findings=[],limitations=['Abstract only.'],references=[{k:d[k] for k in ('pmid','title','doi')} for d in ds],conclusion='Limited evidence.')
            if fault=='second_schema' and stage=='map:1':out.pop('conclusion')
            if fault=='audit_failure':
                from harness.orchestrator.medical_recovery import MedicalRecovery
                original_mutate=MedicalRecovery.mutate
                async def fail(self,change):
                    if change.__name__=='finish':raise ConnectionError('audit persistence failed')
                    return await original_mutate(self,change)
                monkeypatch.setattr(MedicalRecovery,'mutate',fail)
        return LLMResponse(content=json.dumps(out),input_tokens=10,output_tokens=10,provider='mock',model='mock')
    def build(cfg):
        r=original(cfg);r._config.providers[0].provider.complete=send;return r
    monkeypatch.setattr(factory,'build_router',build)
    success=fault in {'none','map','synthesis','local'}
    if success:await setup.run()
    else:
        with pytest.raises(RuntimeError):await setup.run()
    wf=await setup.read();p=wf.evidence_progress['analysis']
    assert len(setup.searches)==1
    assert counts.get('map:1',0)<=2 and counts.get('map:2',0)<=1
    assert counts.get('synthesis',0)<=2
    if fault in {'two_maps','map_and_synthesis'}:
        assert counts['map:1']==2
        assert stages[-1]==('map:2' if fault=='two_maps' else 'synthesis')
        assert counts[stages[-1]]==1
    if fault in {'local','local_error'}:assert 'synthesis' not in stages and len(stages)==2
    if fault=='local':
        assert p['aggregation']['mode']=='lossless_local' and p['aggregation']['model_call'] is False
        assert p['input_tokens']==20 and p['output_tokens']==20
    if fault in {'second_schema','safety','evidence_changed'}:assert not p.get('partial_reports')
    if success:
        before=list(setup.calls);await setup.run(resume=True);assert setup.calls==before

@pytest.mark.asyncio
@pytest.mark.parametrize('fault',['config','epoch','redis','reservation','uncertain','tamper','b11','unknown_price','expired_price','output_budget','input_budget'])
async def test_analysis_governance_denials(setup,monkeypatch,fault):
    from harness.orchestrator.medical_recovery import acquire,digest
    from harness.orchestrator.review_regeneration import ReviewRegenerationGovernance
    from harness.core.context import LLMResponse
    await configure(setup,monkeypatch)
    wf=await acquire(setup.redis,setup.wf,'owner')
    rec=MedicalRecovery(setup.redis,wf);gov=ReviewRegenerationGovernance(rec,POLICY,agent_type='analysis');rec.model_governance=gov
    n=await gov.allocate('analysis');await rec.call('analysis','model',n,REQUEST,AsyncMock(return_value=LLMResponse(content='bad',input_tokens=1,output_tokens=1)))
    parent=digest([wf.workflow_id,'analysis','model',n]);send=AsyncMock(return_value=LLMResponse(content='{}',input_tokens=1,output_tokens=1))
    request=json.loads(json.dumps(REQUEST))
    if fault=='config':monkeypatch.setenv('HARNESS_ANALYSIS_STRUCTURED_OUTPUT','0')
    elif fault=='epoch':rec.epoch+=1
    elif fault=='redis':monkeypatch.setattr(rec,'mutate',AsyncMock(side_effect=ConnectionError('offline')))
    elif fault=='tamper':await rec.mutate(lambda d:d['operations'][parent]['result'].update(content='altered'))
    elif fault=='uncertain':await rec.mutate(lambda d:d['operations'][parent].update(state='uncertain'))
    elif fault=='unknown_price':gov.policy=None
    elif fault=='expired_price':gov.policy={**POLICY,'valid_until':'2000-01-01T00:00:00+00:00'}
    elif fault=='output_budget':request['kwargs']['max_tokens']=10001
    elif fault=='input_budget':request['args'][0][0]['content']='x'*100001
    if fault in {'reservation','b11'}:
        grant=await gov.claim(parent,1,request,'hash',stage_id='ordinary',evidence_bundle_id='test')
        if fault=='reservation':
            original=rec.mutate
            async def fail(change):
                if change.__name__=='reserve':raise ConnectionError('B10 commit failure')
                return await original(change)
            monkeypatch.setattr(rec,'mutate',fail)
            with pytest.raises(Exception):await rec.call('analysis','model',grant['generation'],request,send)
        else:
            from harness.orchestrator.medical_call_controls import ControlDenied
            exc=ControlDenied('RATE_LIMITED')
            await gov.failed(exc)
            assert (await rec.read())['analysis_regeneration']['state']=='NOT_ADMITTED'
    else:
        with pytest.raises(Exception):await gov.claim(parent,1,request,'hash',stage_id='ordinary',evidence_bundle_id='test')
    assert send.await_count==0

@pytest.mark.asyncio
async def test_both_agents_regenerate_in_one_workflow(setup,monkeypatch):
    import harness.llm.factory as factory
    await configure(setup,monkeypatch)
    monkeypatch.setenv('HARNESS_REVIEW_STRUCTURED_OUTPUT','1');monkeypatch.setenv('HARNESS_REVIEW_STRUCTURED_REGENERATION','1')
    monkeypatch.setenv('HARNESS_REVIEW_REGEN_BUDGET',json.dumps(POLICY))
    await setup.redis.set(setup.ck,seal(initial_checkpoint(setup.wf)))
    original=factory.build_router;counts={'review':0,'analysis':0}
    def build(cfg):
        r=original(cfg);p=r._config.providers[0].provider;send=p.complete
        async def call(messages,**kw):
            response=await send(messages,**kw)
            for name in counts:
                if f'You are the {name.title()} Agent.' in kw['system']:
                    counts[name]+=1
                    if counts[name]==1:response.content='broken JSON'
            return response
        p.complete=call;return r
    monkeypatch.setattr(factory,'build_router',build)
    await setup.run()
    wf=await setup.read();cp=decode(await setup.redis.get(setup.ck),wf.tenant_id,wf.workflow_id)
    assert counts=={'review':2,'analysis':2}
    assert len(cp['model_budget']['entries'])==5
    assert len(setup.searches)==1
    assert cp['review_regeneration']['business_status']=='approved'
    assert cp['analysis_regeneration']['business_status']=='validated'
    before=list(setup.calls);await setup.run(resume=True);assert setup.calls==before

@pytest.mark.asyncio
async def test_distinct_budget_policies_fail_closed(setup,monkeypatch):
    await configure(setup,monkeypatch)
    monkeypatch.setenv('HARNESS_REVIEW_STRUCTURED_OUTPUT','1');monkeypatch.setenv('HARNESS_REVIEW_STRUCTURED_REGENERATION','1')
    monkeypatch.setenv('HARNESS_REVIEW_REGEN_BUDGET',json.dumps({**POLICY,'workflow_nusd':20000000}))
    await setup.redis.set(setup.ck,seal(initial_checkpoint(setup.wf)))
    with pytest.raises(RuntimeError):await setup.run()
    assert setup.calls==[] and setup.searches==[]

@pytest.mark.asyncio
async def test_recovery_journal_forgery_rejected(setup,monkeypatch):
    import copy
    from harness.agents.analysis_structured_output import validate_analysis_journal
    from harness.orchestrator.evidence import EvidenceStore
    await configure(setup,monkeypatch);await setup.run()
    wf=await setup.read();cp=decode(await setup.redis.get(setup.ck),wf.tenant_id,wf.workflow_id)
    bundle=await EvidenceStore(setup.redis).load_bundle(tenant_id=wf.tenant_id,workflow_id=wf.workflow_id,reference=wf.evidence_reference)
    p=wf.evidence_progress['analysis'];out=wf.result['report'];review=json.loads(wf.result['review'])
    for key in ('response','response_sha256','candidate_sha256','request_hash','config_fingerprint','evidence_hash','operation_id'):
        bad=copy.deepcopy(p);bad['attempts'][0]['structured_attempts'][0][key]='altered'
        with pytest.raises(Exception):validate_analysis_journal(bad,cp['operations'],cp,bundle,out,review)
    altered=copy.deepcopy(out);altered['conclusion']='Different conclusion.'
    with pytest.raises(Exception):validate_analysis_journal(p,cp['operations'],cp,bundle,altered,review)

@pytest.mark.asyncio
@pytest.mark.parametrize('fault',['audit_first','audit_extra','resume_after_analysis','no_review_approval','shared_cost','scope_mismatch'])
async def test_analysis_handoff_boundaries(setup,monkeypatch,fault):
    import harness.llm.factory as factory
    from harness.workers import research_workflow_job as job
    await configure(setup,monkeypatch,**({'workflow_nusd':310000} if fault=='shared_cost' else {}))
    original=factory.build_router;seen=[]
    def build(cfg):
        r=original(cfg);p=r._config.providers[0].provider;send=p.complete
        async def call(messages,**kw):
            response=await send(messages,**kw)
            if 'You are the Review Agent.' in kw['system'] and fault=='no_review_approval':
                value=json.loads(response.content)
                value['blocking_issues']=[dict(pmid='1',claim_id='1:1',claim='Limited evidence.',reason='Rejected',evidence=None)]
                response.content=json.dumps(value)
            if 'You are the Analysis Agent.' in kw['system']:
                seen.append(response.content)
                if len(seen)==1 and fault in {'audit_extra','resume_after_analysis','scope_mismatch'}:response.content='broken'
            return response
        p.complete=call;return r
    monkeypatch.setattr(factory,'build_router',build)
    if fault.startswith('audit_'):
        saved=job.save_owned_workflow
        async def fail(redis,wf):
            records=wf.evidence_progress.get('analysis',{}).get('attempts',[{}])[0].get('structured_attempts',[])
            if len(records)>=(1 if fault=='audit_first' else 2):raise ConnectionError('restricted audit write failed')
            return await saved(redis,wf)
        monkeypatch.setattr(job,'save_owned_workflow',fail)
    if fault=='scope_mismatch':
        from harness.agents.medical_structured_output import MedicalStructuredOutputHandler
        from dataclasses import replace
        original_intent=MedicalStructuredOutputHandler.request_regeneration
        def wrong(self,*args,**kw):return replace(original_intent(self,*args,**kw),stage_id='map:9')
        monkeypatch.setattr(MedicalStructuredOutputHandler,'request_regeneration',wrong)
    snapshot={};save_node=MedicalRecovery.save_node
    if fault=='resume_after_analysis':
        async def crash(self,record):
            await save_node(self,record)
            if record.agent_type=='analysis':
                snapshot.update(wf=await setup.redis.get(setup.wk),cp=await setup.redis.get(setup.ck))
                raise RuntimeError('isolated crash boundary')
        monkeypatch.setattr(MedicalRecovery,'save_node',crash)
    if fault=='shared_cost':
        # First two results consume only actual synthetic cost, not full reservations.
        # Tighten the global ceiling to deny the initial Research reservation instead.
        policy={**POLICY,'workflow_nusd':1}
        monkeypatch.setenv('HARNESS_ANALYSIS_REGEN_BUDGET',json.dumps(policy))
        await setup.redis.set(setup.ck,seal(initial_checkpoint(setup.wf)))
    with pytest.raises(Exception):await setup.run()
    if fault=='resume_after_analysis':
        await setup.redis.set(setup.wk,snapshot['wf']);await setup.redis.set(setup.ck,snapshot['cp'])
        before=await setup.read();calls=list(setup.calls)
        await setup.redis.set('isolated:b9:release','untouched')
        monkeypatch.setattr(MedicalRecovery,'save_node',save_node)
        monkeypatch.setattr('harness.orchestrator.medical_recovery.executor_stopped',lambda executor:True)
        await setup.run(resume=True)
        after=await setup.read()
        assert after.status=='completed' and after.analysis_run_id==before.analysis_run_id
        assert setup.calls==calls and len(seen)==2
        assert await setup.redis.get('isolated:b9:release')=='untouched'
    elif fault=='no_review_approval':assert seen==[]
    elif fault=='shared_cost':assert setup.calls==[]
    else:assert len(seen)==(2 if fault=='audit_extra' else 1)
