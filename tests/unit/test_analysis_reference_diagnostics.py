"""No network or Redis: exercise the production Analysis response path."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harness.agents.analysis_agent import AnalysisAgent
from harness.core.context import LLMResponse


@pytest.mark.asyncio
@pytest.mark.parametrize("case,path", [
    ("ok", None), ("included", "included_pmids"),
    ("title", "references[0].title"), ("doi", "references[0].doi"),
    ("question", "research_question"), ("finding", "evidence_summary[0].pmids"),
    ("prose", "conclusion"), ("pdf", "references[0].pmid"),
])
async def test_analysis_diagnostics_persist(case, path):
    doc = dict(pmid="123", title="Trusted title", doi=None)
    report = dict(research_question="original query", search_source="pubmed",
        evidence_scope="metadata_and_abstracts", included_pmids=["123"],
        evidence_summary=[dict(text="Limited abstract evidence", pmids=["123"])],
        supported_findings=[], uncertain_findings=[], disputed_findings=[],
        limitations=["Abstract only"], references=[doc.copy()], conclusion="Limited evidence")
    if case == "included": report["included_pmids"] = ["999"]
    if case in {"title", "doi"}: report["references"][0][case] = "invented"
    if case == "question": report["research_question"] = "paraphrased question"
    if case == "finding": report["evidence_summary"][0]["pmids"] = ["999"]
    if case == "prose": report["conclusion"] = "Supported by PMID: 999"
    if case == "pdf": report["references"][0]["pmid"] = "pdf-unreviewed-memory-lead"
    # Satisfy the existing upstream Research citation validation before testing
    # Analysis diagnostics. The earlier fixture omitted its quote and reference.
    evidence_doc = dict(doc, abstract="Limited abstract evidence")
    bundle = SimpleNamespace(documents=[evidence_doc], query="original query", missing_pmids=[],
        reference=lambda: SimpleNamespace(model_dump=lambda: {"id": "trusted"}),
        model_dump=lambda: dict(documents=[evidence_doc], query="original query"))
    base = dict(complete=True, processed_pmids=["123"], decision="approved")
    research = dict(base, analyses=[dict(pmid="123", title=doc["title"],
        quote=evidence_doc["abstract"], conclusion="Limited")])
    review = dict(base, reviews=[dict(status="approved", reviewed_pmids=["123"],
        blocking_issues=[], non_blocking_notes=[], needs_clarification=[])])
    saved = {}
    async def persist(name, value): saved[name] = copy.deepcopy(value)
    binding = dict(tenant_id="t", workflow_id="w", reference=lambda: {"id": "trusted"},
        store=SimpleNamespace(load_bundle=AsyncMock(return_value=bundle)), persist=persist)
    agent = SimpleNamespace(_pubmed_binding=binding, build_system_prompt=lambda ctx: "test",
        _check_cancelled=AsyncMock(), _check_cost_budget=AsyncMock(),
        _llm_router=SimpleNamespace(complete=AsyncMock(return_value=LLMResponse(content=json.dumps(report)))))
    ctx = SimpleNamespace(tenant_id="t", max_tokens=24000, metadata=dict(workflow_id="w",
        evidence_reference={"id": "trusted"}, research_output=json.dumps(research),
        review_output=json.dumps(review), review_progress=base))
    result = json.loads((await AnalysisAgent._call_llm(agent, ctx, [], "")).content)
    progress = saved["analysis"]
    if path is None:
        assert progress["complete"] and "error" not in result
        assert result["references"] == [doc]
    else:
        assert not progress["complete"] and progress["error"] == result["error"]
        assert path in [e["field_path"] for e in progress["validation_errors"]]
        assert "invented" not in json.dumps(progress)
        assert result["error"] == ("REPORT_UNKNOWN_PMID" if case in {"finding", "prose"} else "REPORT_REFERENCE_MISMATCH")


def test_prompt_specifies_trusted_metadata():
    prompt = AnalysisAgent.build_system_prompt(None, None)
    assert "evidence.query" in prompt and "preserve null DOI" in prompt
    assert "not approved PubMed evidence" in prompt
