"""Review production response path with FakeRedis and a counted Mock router."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harness.agents.pubmed_workflow import complete_evidence
from harness.agents.medical_structured_output import review_configuration
from harness.core.context import LLMResponse
from harness.orchestrator.evidence import EvidenceStore

DOC = dict(pmid="1", title="Trial", abstract="Limited evidence.", doi=None,
           authors=[], journal=None, publication_date=None, publication_types=[],
           pubmed_url="https://pubmed.ncbi.nlm.nih.gov/1/", source="pubmed",
           retrieved_at="2026-12-10T00:00:00+00:00")
VALID = dict(assessment="Checked", blocking_issues=[], non_blocking_notes=[],
             needs_clarification=[], reviewed_pmids=["1"])
RAW = json.dumps(VALID)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def forbidden(*a, **k):
        raise AssertionError("network forbidden")
    monkeypatch.setattr("httpx.AsyncClient.send", forbidden)


async def run_review(redis_client, text, *, enabled=True, regen=False, store_error=False,
                     persistence_error=False, exception=None, tool_calls=None):
    store = EvidenceStore(redis_client)
    ref = (await store.save_bundle(tenant_id="t", workflow_id="w", query="q",
        retrieved_at=DOC["retrieved_at"], documents=[DOC], pmids=["1"], missing_pmids=[])).model_dump()
    snapshots = []
    async def persist(name, progress):
        if persistence_error and any("structured_output" in a for a in progress.get("batch_attempts", [])):
            raise RuntimeError("audit unavailable")
        snapshots.append(copy.deepcopy(progress))
    if store_error:
        ref = {**ref, "content_hash": "0" * 64}
    research = dict(complete=True, processed_pmids=["1"], analyses=[dict(
        pmid="1", title=DOC["title"], quote=DOC["abstract"], conclusion="Limited conclusion")])
    response = LLMResponse(content=text, input_tokens=10, output_tokens=5, tool_calls=tool_calls or [])
    router = SimpleNamespace(complete=AsyncMock(return_value=response, side_effect=exception))
    tool = AsyncMock(side_effect=AssertionError("tools forbidden"))
    binding = dict(tenant_id="t", workflow_id="w", store=store, reference=lambda: ref,
                   persist=persist, publish=AsyncMock())
    if enabled or regen:
        binding["review_structured"] = dict(enabled=enabled, regeneration_requested=regen)
    agent = SimpleNamespace(agent_type="review", _pubmed_binding=binding, _llm_router=router,
        _tool_registry=SimpleNamespace(execute=tool), _check_cancelled=AsyncMock(),
        _check_cost_budget=AsyncMock(), _emit_event=AsyncMock(),
        _safety_pipeline=SimpleNamespace(check_output=AsyncMock(return_value=SimpleNamespace(blocked=False)),
                                        redact=lambda value: value))
    ctx = SimpleNamespace(tenant_id="t", run_id="r", step_count=1, max_tokens=24000,
        metadata=dict(workflow_id="w", evidence_reference=ref, research_output=json.dumps(research)))
    if persistence_error:
        with pytest.raises(RuntimeError, match="audit unavailable"):
            await complete_evidence(agent, ctx)
        result = None
    else:
        result = json.loads((await complete_evidence(agent, ctx)).content)
    assert tool.await_count == 0
    assert router.complete.await_count <= 1
    return result, snapshots, router


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [RAW, '```json\n'+RAW+'\n```', 'Before\n'+RAW+'\nAfter', RAW[:-1]+',}'])
async def test_accept(redis_client, text):
    result, snapshots, router = await run_review(redis_client, text)
    assert result["decision"] == "approved" and result["error"] is None
    audit = snapshots[-1]["batch_attempts"][0]["structured_output"]
    assert audit["business_validation"] == "approved" and audit["extra_generations"] == 0
    assert snapshots[-1]["batch_attempts"][0]["response"] == text
    assert router.complete.await_count == 1
    assert "response" not in audit and "candidate" not in audit


@pytest.mark.asyncio
@pytest.mark.parametrize("text,code", [
    (RAW+RAW, "STRUCTURED_AMBIGUOUS_JSON"),
    (RAW[:-1]+',"assessment":"again"}', "STRUCTURED_DUPLICATE_KEY"),
    (RAW.replace('"Checked"', 'NaN'), "STRUCTURED_PARSE_FAILED"),
    ('{}', "STRUCTURED_SCHEMA_FAILED"),
    (RAW.replace('"Checked"', '42'), "STRUCTURED_SCHEMA_FAILED"),
    (RAW[:-1], "STRUCTURED_PARSE_FAILED"),
])
async def test_reject_no_regeneration(redis_client, text, code):
    result, snapshots, _ = await run_review(redis_client, text, regen=True)
    assert result["error"] == "INVALID_REVIEW_SCHEMA"
    audit = snapshots[-1]["batch_attempts"][0]["structured_output"]
    assert audit["error_code"] == code
    assert audit["regeneration_error"] == "STRUCTURED_REGEN_NOT_ADMITTED"
    assert audit["business_validation"] == "not_evaluated"


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value,error", [
    ("pmid", "999", "REVIEW_CLAIM_MISMATCH"),
    ("claim", "invented", "REVIEW_CLAIM_MISMATCH"),
    ("evidence", "invented", "REVIEW_EVIDENCE_MISMATCH"),
    ("claim_id", "unknown", "REVIEW_CLAIM_MISMATCH"),
])
async def test_business_rejection(redis_client, field, value, error):
    data = copy.deepcopy(VALID)
    issue = dict(pmid="1", claim_id="1:1", claim="Limited conclusion", reason="Concern", evidence=DOC["abstract"])
    issue[field] = value
    data["non_blocking_notes"] = [issue]
    result, snapshots, _ = await run_review(redis_client, '```json\n'+json.dumps(data)+'\n```', regen=True)
    assert result["error"] == error
    assert snapshots[-1]["batch_attempts"][0]["structured_output"]["business_error"] == error


@pytest.mark.asyncio
async def test_rejected_stays_rejected(redis_client):
    data = copy.deepcopy(VALID)
    data["blocking_issues"] = [dict(pmid="1", claim_id="1:1", claim="Limited conclusion",
                                    reason="Concern", evidence=None)]
    result, _, _ = await run_review(redis_client, json.dumps(data), regen=True)
    assert result["decision"] == "rejected"


@pytest.mark.asyncio
async def test_wrong_coverage(redis_client):
    result, _, _ = await run_review(redis_client, json.dumps({**VALID, "reviewed_pmids": ["2"]}), regen=True)
    assert result["error"] == "INCOMPLETE_PMID_COVERAGE"


@pytest.mark.asyncio
async def test_untrusted_bundle(redis_client):
    result, _, router = await run_review(redis_client, RAW, store_error=True)
    assert result["error"] == "REFERENCE_MISMATCH"
    assert router.complete.await_count == 0


@pytest.mark.asyncio
async def test_audit_failure(redis_client):
    await run_review(redis_client, RAW, persistence_error=True)


@pytest.mark.asyncio
async def test_unknown_call_no_resend(redis_client):
    from harness.orchestrator.medical_call_controls import ControlUncertain
    result, snapshots, _ = await run_review(redis_client, RAW, regen=True,
                                           exception=ControlUncertain("UNKNOWN"))
    assert result["error"]
    assert snapshots[-1]["batch_attempts"][0]["status"] == "outcome_unresolved"
    assert "structured_output" not in snapshots[-1]["batch_attempts"][0]


@pytest.mark.asyncio
async def test_tools_rejected(redis_client):
    from harness.core.context import ToolCall
    result, _, _ = await run_review(redis_client, RAW, tool_calls=[ToolCall(id="x",name="pubmed_evidence",args={})])
    assert result["error"] == "UNEXPECTED_MODEL_TOOL_CALL"


@pytest.mark.asyncio
@pytest.mark.parametrize("text,ok", [(RAW, True), ('```json\n'+RAW+'\n```', False)])
async def test_default_path(redis_client, text, ok):
    result, snapshots, _ = await run_review(redis_client, text, enabled=False)
    assert (result["error"] is None) == ok
    assert "structured_output" not in snapshots[-1]["batch_attempts"][0]


def test_configuration(monkeypatch):
    monkeypatch.delenv("HARNESS_REVIEW_STRUCTURED_OUTPUT", raising=False)
    monkeypatch.delenv("HARNESS_REVIEW_STRUCTURED_REGENERATION", raising=False)
    assert review_configuration() is None
    monkeypatch.setenv("HARNESS_REVIEW_STRUCTURED_REGENERATION", "1")
    assert review_configuration()["regeneration_admitted"] is False


def test_diagnostic_redacts_extra_keys():
    from harness.agents.medical_structured_output import MedicalStructuredOutputHandler
    from harness.agents.review_protocol import ReviewResult
    result = MedicalStructuredOutputHandler(enabled=True).process(
        json.dumps({**VALID, "SECRET_SENTINEL": "SECRET_SENTINEL"}), ReviewResult, attempt_id="a")
    assert "SECRET_SENTINEL" not in json.dumps(result.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("tamper", [None, "response", "response_sha256", "candidate_sha256", "processing", "version"])
async def test_persisted_transformation_recheck(redis_client, tamper):
    from harness.agents.medical_structured_output import validated_review_attempt
    from harness.orchestrator.evidence import EvidenceError
    _, snapshots, _ = await run_review(redis_client, '```json\n'+RAW+'\n```')
    attempt = json.loads(json.dumps(snapshots[-1]["batch_attempts"][0]))
    if tamper:
        if tamper == "response":
            attempt["response"] = RAW
        else:
            attempt["structured_output"][tamper] = "tampered"
        with pytest.raises(EvidenceError, match="REVIEW_NOT_VERIFIED"):
            validated_review_attempt(attempt)
    else:
        assert validated_review_attempt(attempt) == VALID
