"""Local, deterministic Review protocol. Never infer decisions from prose."""
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from harness.agents.citation_recovery import locate_span


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    pmid: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence: str | None  # exact source excerpt when available, otherwise null


class ReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    assessment: str = Field(min_length=1)
    blocking_issues: list[ReviewIssue]
    non_blocking_notes: list[ReviewIssue]
    needs_clarification: list[ReviewIssue]
    reviewed_pmids: list[str]


def evaluate_review(data, claims, documents, safety, *, evidence_bundle=None):
    """Return a safe audit record even for invalid structured output."""
    pmids = [d["pmid"] for d in documents]
    redact = getattr(safety, "redact", None)

    def text(value):
        if not isinstance(value, str):
            return None
        try:
            result = redact(value) if callable(redact) else None
            return result if isinstance(result, str) else "[withheld: redaction unavailable]"
        except Exception:
            return "[withheld: redaction failed]"

    record = dict(status="failed", assessment=text(data.get("assessment")) if isinstance(data, dict) else None,
                  batch_pmids=pmids, issue_pmids=[], issue_pmids_unknown=False, reviewed_pmids=[],
                  blocking_issues=[], non_blocking_notes=[], needs_clarification=[])
    categories = ("blocking_issues", "non_blocking_notes", "needs_clarification")
    if evidence_bundle is not None:
        trusted = {d["pmid"]: d for d in evidence_bundle.documents}
        if any(trusted.get(d["pmid"]) != d for d in documents):
            record["error"] = "REVIEW_EVIDENCE_MISMATCH"
            record["source_binding_valid"] = False
            return record
    # Only schema fields are retained; requests, unknown extras and raw responses are not.
    for category in categories:
        values = data.get(category, []) if isinstance(data, dict) else []
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                record[category].append({"reason": text(value), "pmid": None})
                record["issue_pmids_unknown"] = True
                continue
            pmid = value.get("pmid") if value.get("pmid") in pmids else None
            item = {k: text(value.get(k)) for k in ("claim_id", "claim", "reason", "evidence")}
            item["pmid"] = pmid
            record[category].append(item)
            if pmid is None:
                record["issue_pmids_unknown"] = True
            elif pmid not in record["issue_pmids"]:
                record["issue_pmids"].append(pmid)
    try:
        result = ReviewResult.model_validate(data)
    except ValidationError:
        record["error"] = "INVALID_REVIEW_SCHEMA"
        return record
    if not result.assessment.strip():
        record["error"] = "INVALID_REVIEW_SCHEMA"
        return record
    if len(result.reviewed_pmids) != len(pmids) or set(result.reviewed_pmids) != set(pmids):
        record["error"] = "INCOMPLETE_PMID_COVERAGE"
        return record
    record["reviewed_pmids"] = pmids
    by_claim = {c["claim_id"]: c for c in claims}
    by_pmid = {d["pmid"]: d for d in documents}
    for category in categories:
        for index, issue in enumerate(getattr(result, category)):
            claim = by_claim.get(issue.claim_id)
            field = reason = None
            if claim is None:
                field, reason = "claim_id", "unknown_claim_id"
            elif issue.pmid not in by_pmid or claim["pmid"] != issue.pmid:
                field, reason = "pmid", "pmid_does_not_match_claim_and_batch"
            elif claim["conclusion"] != issue.claim:
                field, reason = "claim", "claim_not_identical_to_research_conclusion"
            elif not issue.reason.strip():
                field, reason = "reason", "empty_reason"
            if field:
                record["error"] = "REVIEW_CLAIM_MISMATCH"
                record["validation_error"] = {"field": f"{category}[{index}].{field}", "reason": reason,
                    "pmid": issue.pmid if issue.pmid in by_pmid else None,
                    "claim_id": issue.claim_id if claim else None}
                return record
            source = by_pmid[issue.pmid]
            # Only application-loaded evidence can enable recovery. Never repair
            # the raw model response; keep a separate provenance-bearing audit.
            if (evidence_bundle is not None and issue.evidence is not None
                    and not any(issue.evidence in value for value in
                                (source["title"], source["abstract"]) if value)):
                located = locate_span(issue.evidence, source["abstract"])
                if located["kind"] == "exact_restoration_candidate":
                    item = record[category][index]
                    item.update(model_evidence=text(issue.evidence),
                        resolved_evidence=text(located["original_excerpt"]),
                        evidence=text(located["original_excerpt"]),
                        evidence_recovery=dict(method="unique_nbsp_recovery",
                            pmid=issue.pmid, field="abstract",
                            evidence_reference=evidence_bundle.reference().model_dump(),
                            start=located["start"], end=located["end"],
                            differences=located["differences"]))
                    issue.evidence = located["original_excerpt"]
            if issue.evidence is not None and (not issue.evidence.strip() or not any(
                    issue.evidence in value for value in (source["title"], source["abstract"]) if value)):
                record["error"] = "REVIEW_EVIDENCE_MISMATCH"
                record["validation_error"] = {"field": f"{category}[{index}].evidence",
                    "reason": "evidence_not_nonempty_contiguous_verbatim_title_or_abstract",
                    "pmid": issue.pmid, "claim_id": issue.claim_id}
                return record
    record["status"] = ("rejected" if result.blocking_issues else
                        "needs_clarification" if result.needs_clarification else "approved")
    record["error"] = {"rejected": "REVIEW_REJECTED_CLAIMS",
                       "needs_clarification": "REVIEW_NEEDS_CLARIFICATION", "approved": None}[record["status"]]
    return record
