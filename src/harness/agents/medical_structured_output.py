"""Offline structured-output processing. No model or tool execution capability."""
from dataclasses import dataclass, field
import hashlib
import os
from typing import Any

from harness.llm.structured import StructuredOutputRouter, StructuredParseError, extract_json_candidate

ERROR_CODES = frozenset({
    "STRUCTURED_PARSE_FAILED", "STRUCTURED_AMBIGUOUS_JSON", "STRUCTURED_DUPLICATE_KEY",
    "STRUCTURED_SCHEMA_FAILED", "STRUCTURED_REGEN_EXHAUSTED", "STRUCTURED_REGEN_NOT_ADMITTED",
})


def review_configuration():
    """Trusted configuration; Worker admission is still required per attempt."""
    enabled = os.environ.get("HARNESS_REVIEW_STRUCTURED_OUTPUT", "0") == "1"
    regeneration = os.environ.get("HARNESS_REVIEW_STRUCTURED_REGENERATION", "0") == "1"
    if not enabled and not regeneration:
        return None
    from harness.orchestrator.review_regeneration import budget_configuration
    budget = budget_configuration() if regeneration else None
    from harness.agents.review_protocol import ReviewResult
    import json
    return dict(version=1, enabled=enabled, regeneration_requested=regeneration,
                regeneration_admitted=False, policy_version="review-regeneration-v2",
                token_estimator="utf8-125pct-framing4096-per-message64-v1",
                schema_sha256=_sha(json.dumps(ReviewResult.model_json_schema(), sort_keys=True)),
                **({"budget": budget} if budget else {}))


@dataclass(frozen=True)
class RegenerationIntent:
    """Agent LLMRouter governance input, not permission to send by itself."""
    operation_id: str
    parent_attempt_id: str
    generation: int
    route: str = "agent_llm_router"


@dataclass(frozen=True)
class RegenerationRequest:
    """Handler classification only; Worker alone reserves identity and sends."""
    parent_operation_id: str
    batch_id: int
    evidence_hash: str
    response_hash: str
    error_code: str
    agent_type: str = "review"
    stage_id: str | None = None


@dataclass
class StructuredOutcome:
    # Raw content is caller-owned restricted data, never automatically logged.
    original_response: str = field(repr=False)
    original_sha256: str
    attempt_id: str
    candidate: str | None = field(default=None, repr=False)
    candidate_sha256: str | None = None
    value: Any = field(default=None, repr=False)
    error_code: str | None = None
    events: list[dict] = field(default_factory=list)
    model_calls: int = 0


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validated_review_attempt(attempt):
    """Revalidate a persisted local transformation; never trust a repaired value."""
    from harness.agents.review_protocol import ReviewResult
    from harness.orchestrator.evidence import EvidenceError, canonical
    record = attempt["structured_output"]
    try:
        if record["version"] != 1:
            raise ValueError()
        outcome = MedicalStructuredOutputHandler(enabled=True).process(
            attempt["response"], ReviewResult, attempt_id=record["attempt_id"])
        if (outcome.error_code or record["response_sha256"] != outcome.original_sha256
                or record["candidate_sha256"] != outcome.candidate_sha256
                or canonical(record["processing"]) != canonical(outcome.events)):
            raise ValueError()
        return outcome.value.model_dump()
    except (KeyError, TypeError, ValueError):
        raise EvidenceError("REVIEW_NOT_VERIFIED") from None


def review_regeneration_allowed(outcome):
    if outcome.error_code == "STRUCTURED_PARSE_FAILED":
        return not any(e.get("stage") == "nonstandard_number" for e in outcome.events)
    if outcome.error_code == "STRUCTURED_SCHEMA_FAILED":
        fields = [f for e in outcome.events for f in e.get("fields", ())]
        return bool(fields) and all(tuple(path) == ("assessment",) and
            kind in {"missing", "string_type", "string_too_short"} for path, kind in fields)
    return False


def analysis_configuration():
    enabled = os.environ.get("HARNESS_ANALYSIS_STRUCTURED_OUTPUT", "0") == "1"
    regeneration = os.environ.get("HARNESS_ANALYSIS_STRUCTURED_REGENERATION", "0") == "1"
    if not enabled and not regeneration:
        return None
    from harness.orchestrator.review_regeneration import budget_configuration
    from harness.agents.analysis_agent import ResearchReport
    import json
    budget = budget_configuration("HARNESS_ANALYSIS_REGEN_BUDGET") if regeneration else None
    return dict(version=1, enabled=enabled, regeneration_requested=regeneration,
                regeneration_admitted=False, policy_version="analysis-regeneration-v1",
                token_estimator="utf8-125pct-framing4096-per-message64-v1",
                schema_sha256=_sha(json.dumps(ResearchReport.model_json_schema(), sort_keys=True)),
                **({"budget": budget} if budget else {}))


def analysis_regeneration_allowed(outcome):
    return (outcome.error_code == "STRUCTURED_PARSE_FAILED"
            and any(e.get("stage") in {"json_parse", "extraction"} for e in outcome.events)
            and not any(e.get("stage") == "nonstandard_number" for e in outcome.events))


def remove_trailing_commas(text: str) -> tuple[str, list[int]]:
    """Remove only commas outside strings immediately preceding ] or }."""
    quoted = escaped = False
    removed = []
    for i, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == ",":
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] in "}]":
                removed.append(i)
    positions = set(removed)
    return "".join(c for i, c in enumerate(text) if i not in positions), removed


class MedicalStructuredOutputHandler:
    def __init__(self, *, enabled: bool = False, enable_regeneration: bool = False):
        if enable_regeneration:
            raise StructuredParseError("STRUCTURED_REGEN_NOT_ADMITTED", "governance")
        self.enabled = enabled

    def request_regeneration(self, outcome, *, parent_operation_id=None, batch_id=None, evidence_hash=None,
                             agent_type="review", stage_id=None):
        eligible = isinstance(outcome, StructuredOutcome) and (analysis_regeneration_allowed(outcome) if agent_type == "analysis"
                    else review_regeneration_allowed(outcome) if agent_type == "review" else False)
        if (not self.enabled or not isinstance(outcome, StructuredOutcome)
                or not eligible or not parent_operation_id
                or type(batch_id) is not int or batch_id < 1 or not evidence_hash):
            raise StructuredParseError("STRUCTURED_REGEN_NOT_ADMITTED", "governance")
        return RegenerationRequest(parent_operation_id, batch_id, evidence_hash,
                                   outcome.original_sha256, outcome.error_code, agent_type, stage_id)

    def process(self, text: str, response_model, *, attempt_id: str) -> StructuredOutcome:
        result = StructuredOutcome(text, _sha(text), attempt_id)
        raw = text
        try:
            if self.enabled:
                raw, span = extract_json_candidate(text)
                result.events.append(dict(stage="extraction", span=span, changed=raw != text))
            result.candidate, result.candidate_sha256 = raw, _sha(raw)
            try:
                result.value = StructuredOutputRouter.parse_response(raw, response_model, extract=False)
            except StructuredParseError as exc:
                result.events.append(dict(stage=exc.stage, code=exc.code, fields=exc.fields))
                if not self.enabled or exc.stage != "json_parse" or exc.code != "STRUCTURED_PARSE_FAILED":
                    raise
                repaired, offsets = remove_trailing_commas(raw)
                if not offsets:
                    raise
                result.events.append(dict(stage="local_conversion", operation="remove_trailing_commas",
                                          offsets=offsets, before_sha256=_sha(raw), after_sha256=_sha(repaired)))
                result.candidate, result.candidate_sha256 = repaired, _sha(repaired)
                result.value = StructuredOutputRouter.parse_response(repaired, response_model, extract=False)
            result.events.append(dict(stage="schema_validation", status="validated"))
        except StructuredParseError as exc:
            result.error_code = exc.code
            result.events.append(dict(stage=exc.stage, code=exc.code, fields=exc.fields))
        return result
