"""Application-owned partitions of one immutable evidence bundle.

Views are validation inputs only: never save them as a new EvidenceBundle or
change the original reference/hash. Unknown failures are always fail-closed.
"""
import json

from harness.orchestrator.evidence import EvidenceError

ISOLATABLE = frozenset({
    "INVALID_MODEL_OR_EVIDENCE_RESPONSE", "INVALID_ANALYSIS", "CITATION_MISMATCH",
    "INCOMPLETE_PMID_COVERAGE", "INVALID_REVIEW_SCHEMA", "REVIEW_CLAIM_MISMATCH",
    "REVIEW_EVIDENCE_MISMATCH", "REVIEW_REJECTED_CLAIMS", "REVIEW_NEEDS_CLARIFICATION",
})


def selected_documents(value, bundle, expected_input=None):
    expected = bundle.pmids if expected_input is None else expected_input
    try:
        if (value.get("batch_isolation_version") != 1 or not value.get("complete")
                or value.get("error") or value.get("evidence_reference") != bundle.reference().model_dump()
                or value["input_pmids"] != expected):
            raise ValueError
        planned = value["planned_batches"]
        if [p for b in planned for p in b] != expected or len(set(expected)) != len(expected):
            raise ValueError
        rejected = {b["index"]: b for b in value["rejected_batches"]}
        if len(rejected) != len(value["rejected_batches"]):
            raise ValueError
        for index, batch in rejected.items():
            if (type(index) is not int or not 1 <= index <= len(planned)
                    or batch["pmids"] != planned[index - 1] or batch["error"] not in ISOLATABLE):
                raise ValueError
        accepted = [p for i, batch in enumerate(planned, 1) if i not in rejected for p in batch]
        if (not accepted or value["processed_pmids"] != accepted
                or [p for b in value["batches"] for p in b["pmids"]] != accepted
                or value["all_inputs_valid"] != (not rejected)):
            raise ValueError
        docs = [d for d in bundle.documents if d["pmid"] in accepted]
        if [d["pmid"] for d in docs] != accepted:
            raise ValueError
        return docs
    except (ValueError, TypeError, KeyError):
        raise EvidenceError("BATCH_PARTITION_MISMATCH") from None


def view(bundle, documents):
    return bundle.model_copy(update=dict(documents=documents,
        pmids=[d["pmid"] for d in documents], document_count=len(documents)))


def validate_attempts(progress):
    attempts = progress.get("batch_attempts", [])
    planned = progress["planned_batches"]
    rejected = {b["index"]: b for b in progress["rejected_batches"]}
    if len(attempts) != len(planned):
        raise EvidenceError("BATCH_AUDIT_INCOMPLETE")
    for index, (attempt, pmids) in enumerate(zip(attempts, planned), 1):
        expected = "rejected" if index in rejected else "validated"
        if (attempt.get("index") != index or attempt.get("pmids") != pmids
                or attempt.get("status") != expected
                or expected == "rejected" and attempt.get("error") != rejected[index]["error"]):
            raise EvidenceError("BATCH_AUDIT_INCOMPLETE")


def verify_research(output, progress, bundle):
    """Recheck raw accepted responses; generated provenance cannot authorize itself."""
    from harness.agents.pubmed_workflow import _parse_research_response, build_review_request
    docs = selected_documents(output, bundle)
    if selected_documents(progress, bundle) != docs:
        raise EvidenceError("BATCH_PARTITION_MISMATCH")
    validate_attempts(progress)
    accepted = []
    for attempt in progress["batch_attempts"]:
        if attempt["status"] != "validated":
            continue
        claims = _parse_research_response(attempt["response"], {})["analyses"]
        if [c["pmid"] for c in claims] != attempt["pmids"]:
            raise EvidenceError("BATCH_PARTITION_MISMATCH")
        batch_docs = [d for d in bundle.documents if d["pmid"] in attempt["pmids"]]
        build_review_request(dict(documents=batch_docs, evidence_reference=bundle.reference().model_dump()),
                             claims, {}, recover=True)
        if claims != attempt["validated_output"]:
            raise EvidenceError("BATCH_VALIDATED_OUTPUT_MISMATCH")
        accepted.extend(claims)
    if accepted != output["analyses"] or [a["pmid"] for a in accepted] != [d["pmid"] for d in docs]:
        raise EvidenceError("BATCH_VALIDATED_OUTPUT_MISMATCH")
    return docs


def verify_review(research, review, research_progress, review_progress, bundle):
    from harness.agents.pubmed_workflow import build_review_request
    from harness.agents.review_protocol import evaluate_review
    research_docs = verify_research(research, research_progress, bundle)
    ids = [d["pmid"] for d in research_docs]
    docs = selected_documents(review, bundle, ids)
    if selected_documents(review_progress, bundle, ids) != docs:
        raise EvidenceError("BATCH_PARTITION_MISMATCH")
    validate_attempts(review_progress)
    if review.get("decision") != "approved" or review_progress.get("decision") != "approved":
        raise EvidenceError("REVIEW_NOT_VERIFIED")
    covered = []
    accepted_audits = []
    claims = [{**c, "claim_id": c["pmid"] + ":1"} for c in research["analyses"]]
    for attempt in review_progress["batch_attempts"]:
        if attempt["status"] != "validated":
            continue
        batch_docs = [d for d in bundle.documents if d["pmid"] in attempt["pmids"]]
        _, payload = build_review_request(dict(documents=batch_docs, evidence_reference=bundle.reference().model_dump()),
                                           claims, {}, recover=True)
        if "structured_output" in attempt:
            from harness.agents.medical_structured_output import validated_review_attempt
            data = validated_review_attempt(attempt)
        else:
            data = json.loads(attempt["response"])
        audit = evaluate_review(data, payload["research_analyses"],
                                batch_docs, None, evidence_bundle=bundle)
        if audit["status"] != "approved" or audit["error"]:
            raise EvidenceError("REVIEW_NOT_VERIFIED")
        covered.extend(audit["reviewed_pmids"])
        accepted_audits.extend(attempt["validated_output"])
    if (covered != [d["pmid"] for d in docs] or accepted_audits != review["reviews"]
            or any(a.get("status") != "approved" or a.get("error") for a in accepted_audits)):
        raise EvidenceError("REVIEW_NOT_VERIFIED")
    return docs
