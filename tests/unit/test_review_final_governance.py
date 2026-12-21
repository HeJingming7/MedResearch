"""Final boundary regressions; synthetic prices and no network."""
import copy
import json
import pytest
from harness.agents.medical_structured_output import MedicalStructuredOutputHandler, RegenerationRequest, review_configuration
from harness.agents.review_protocol import ReviewResult
from harness.llm.structured import StructuredParseError
from harness.orchestrator.review_regeneration import ReviewRegenerationGovernance, budget_configuration
from harness.core.context import LLMResponse
from tests.unit.test_structured_output_governance import POLICY, REQUEST, prepare, setup, offline


def test_handler_intent_has_no_sender():
    h=MedicalStructuredOutputHandler(enabled=True)
    out=h.process('invalid',ReviewResult,attempt_id='one')
    intent=h.request_regeneration(out,parent_operation_id='parent',batch_id=1,evidence_hash='hash')
    assert isinstance(intent,RegenerationRequest) and intent.parent_operation_id=='parent'
    assert out.model_calls==0 and not hasattr(intent,'operation_id')


@pytest.mark.parametrize('text',['{}','{} {}','{"x":1,"x":2}'])
def test_handler_noneligible(text):
    h=MedicalStructuredOutputHandler(enabled=True)
    with pytest.raises(StructuredParseError):
        h.request_regeneration(h.process(text,ReviewResult,attempt_id='one'),
                               parent_operation_id='parent',batch_id=1,evidence_hash='hash')


@pytest.mark.parametrize('part',['system','messages','output'])
def test_full_request_ceiling(part):
    request=copy.deepcopy(REQUEST)
    if part=='system':request['kwargs']['system']='x'*100001
    elif part=='messages':request['args'][0].append({'role':'user','content':'feedback'*20000})
    else:request['kwargs']['max_tokens']=10001
    with pytest.raises(Exception,match='REGEN_TOKEN_BUDGET'):
        ReviewRegenerationGovernance(None,POLICY).quote(request)


@pytest.mark.parametrize('raw',[None,'{}','{"input_nusd":0}'])
def test_price_missing(monkeypatch,raw):
    monkeypatch.delenv('HARNESS_REVIEW_REGEN_BUDGET',raising=False)
    if raw is None:
        assert budget_configuration() is None
    else:
        monkeypatch.setenv('HARNESS_REVIEW_REGEN_BUDGET',raw)
        with pytest.raises(Exception):budget_configuration()


@pytest.mark.asyncio
async def test_overrun_blocks_delivery_and_future_calls(setup,monkeypatch):
    gov,rec,parent=await prepare(setup,monkeypatch)
    grant=await gov.claim(parent,1,REQUEST,'hash')
    async def send():return LLMResponse(content='{}',input_tokens=200000,output_tokens=200)
    await rec.call('review','model',grant['generation'],REQUEST,send)
    data=await rec.read()
    entry=data['model_budget']['entries'][grant['operation_id']]
    assert entry['usage_status']=='EXCEEDS_RESERVATION' and entry['released_nusd']==0
    assert entry['charged_nusd']>=entry['actual_nusd']>entry['reserved_nusd']
    assert data['operations'][grant['operation_id']]['state']=='completed'
    with pytest.raises(Exception,match='REGEN_USAGE_EXCEEDS_RESERVATION'):await gov.finish('approved')
    with pytest.raises(Exception,match='REGEN_USAGE_EXCEEDS_RESERVATION'):await gov.allocate('analysis')


def test_schema_in_fingerprint(monkeypatch):
    monkeypatch.setenv('HARNESS_REVIEW_STRUCTURED_OUTPUT','1')
    config=review_configuration()
    assert len(config['schema_sha256'])==64 and config['policy_version']=='review-regeneration-v2'
