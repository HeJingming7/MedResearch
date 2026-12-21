"""Analysis-only orchestration of the shared pure parser and Worker admission.

Raw responses stay in the existing restricted evidence progress journal. This
module has no Provider, tool, Redis or network client and never retries a loop.
"""
from harness.agents.medical_structured_output import (
    MedicalStructuredOutputHandler, analysis_regeneration_allowed, _sha)
from harness.orchestrator.evidence import EvidenceError, canonical


def stage_scope(agent, bundle, stage, batch):
    agent._analysis_stage = dict(workflow_id=bundle.workflow_id, agent_type="analysis",
        stage_id=stage, batch_id=batch, evidence_bundle_id=bundle.evidence_bundle_id,
        evidence_hash=bundle.content_hash)


async def process_analysis_response(agent, ctx, response, *, messages, system, limit,
                                    bundle, progress, attempt, usage, validate):
    """Return a fully validated report; at most one Worker-granted extra response.

    usage is the shared Analysis [input, output] counter, including failed calls.
    The caller has already counted the first response. No truncation is allowed.
    """
    from harness.agents.analysis_agent import ResearchReport
    binding = agent._pubmed_binding
    config = binding["analysis_structured"]
    handler = MedicalStructuredOutputHandler(enabled=True)
    scope = dict(agent._analysis_stage)
    attempt.update(scope)
    records = attempt.setdefault("structured_attempts", [])
    grant = None

    async def inspect(current, parent=None):
        operation = getattr(agent, "_last_model_operation_id", None)
        record = dict(**scope, operation_id=operation, parent_operation_id=parent,
            response=current.content, response_sha256=_sha(current.content),
            input_tokens=current.input_tokens, output_tokens=current.output_tokens,
            extra_generation=parent is not None, final_status="response_received")
        if grant:
            record.update(generation=grant["generation"], request_hash=grant["request_hash"],
                          config_fingerprint=grant["config_fingerprint"])
        records.append(record)
        attempt.update(response=current.content, model_operation_id=operation,
                       input_tokens=current.input_tokens, output_tokens=current.output_tokens)
        await binding["persist"]("analysis", progress)
        if binding.get("analysis_attempt_audit"):
            record.update(await binding["analysis_attempt_audit"](operation))
        if current.tool_calls or current.output_tokens >= limit or sum(usage) > ctx.max_tokens:
            raise EvidenceError("ANALYSIS_RESPONSE_BUDGET_OR_TOOLS")
        if agent._safety_pipeline:
            guard = await agent._safety_pipeline.check_output({"content": current.content})
            if getattr(guard, "blocked", False):
                raise EvidenceError("BATCH_OUTPUT_BLOCKED")
        outcome = handler.process(current.content, ResearchReport,
            attempt_id=f"{bundle.workflow_id}:analysis:{scope['stage_id']}:{len(records)}")
        record.update(attempt_id=outcome.attempt_id, candidate_sha256=outcome.candidate_sha256,
                      processing=outcome.events, error_code=outcome.error_code,
                      final_status="schema_failed" if outcome.error_code else "schema_valid")
        await binding["persist"]("analysis", progress)
        return outcome

    try:
        outcome = await inspect(response)
        if outcome.error_code and config.get("regeneration_requested") and analysis_regeneration_allowed(outcome):
            regenerate = binding.get("analysis_regenerate")
            if regenerate is None:
                records[-1]["regeneration_error"] = "STRUCTURED_REGEN_NOT_ADMITTED"
                raise EvidenceError("INVALID_ANALYSIS_REPORT")
            current = await binding["store"].load_bundle(tenant_id=ctx.tenant_id,
                workflow_id=bundle.workflow_id, reference=binding["reference"]())
            if current.content_hash != bundle.content_hash:
                raise EvidenceError("EVIDENCE_REFERENCE_MISMATCH")
            # No raw failed answer or unsanitized exception enters feedback.
            feedback = dict(error_code=outcome.error_code, schema=ResearchReport.model_json_schema(),
                instruction="Return complete JSON for the original task. Correct syntax only. Never invent or change evidence, citations or trusted identities.")
            retry_messages = messages + [{"role": "user", "content": canonical(feedback)}]
            size = len(canonical(retry_messages).encode()) + len(system.encode()) + 512
            reserve_input = max(size, 80000) if scope["stage_id"] != "ordinary" else size
            if (size > 58000 or sum(usage) + reserve_input + limit > ctx.max_tokens):
                raise EvidenceError("ANALYSIS_CONTEXT_BUDGET")
            await agent._check_cancelled(ctx)
            await agent._check_cost_budget(ctx)
            parent = attempt.get("model_operation_id")
            intent = handler.request_regeneration(outcome, parent_operation_id=parent,
                batch_id=scope["batch_id"], evidence_hash=bundle.content_hash,
                agent_type="analysis", stage_id=scope["stage_id"])
            response, grant = await regenerate(intent=intent, messages=retry_messages,
                                                system=system, max_tokens=limit)
            usage[0] += response.input_tokens
            usage[1] += response.output_tokens
            outcome = await inspect(response, parent)
        if outcome.error_code:
            raise EvidenceError("INVALID_ANALYSIS_REPORT")
        validate(outcome.value)
        records[-1]["final_status"] = "validated"
        attempt["status"] = "validated"
        if grant:
            await binding["analysis_regeneration_finish"]("validated")
        await binding["persist"]("analysis", progress)
        return outcome.value
    except Exception as exc:
        from harness.orchestrator.medical_call_controls import ControlDenied
        from harness.orchestrator.medical_recovery import RecoveryError
        code = str(exc) if isinstance(exc, EvidenceError) else "ANALYSIS_EXECUTION_FAILED"
        if records:
            records[-1].update(final_status="failed", business_error=code)
            if isinstance(exc, (ControlDenied, RecoveryError)):
                records[-1]["governance_error"] = str(exc)
        if grant:
            await binding["analysis_regeneration_finish"]("failed", code)
        await binding["persist"]("analysis", progress)
        raise


def validate_analysis_journal(progress, operations, checkpoint, bundle, output, review):
    """Recovery replays local validation only; it can never regenerate a report."""
    from harness.agents.analysis_agent import ResearchReport
    from harness.orchestrator.medical_recovery import digest, RecoveryError
    attempts = progress.get("batches", progress.get("attempts", []))
    enabled = bool(checkpoint.get("analysis_stages"))
    accepted, used = {}, set()
    if enabled and not attempts:
        raise RecoveryError("BLOCKED")
    for attempt in attempts:
        records = attempt.get("structured_attempts")
        if not records:
            if enabled:
                raise RecoveryError("BLOCKED")
            continue  # Historical default-off journals retain their old validation.
        if len(records) not in (1, 2) or attempt.get("status") != "validated":
            raise RecoveryError("BLOCKED")
        for index, record in enumerate(records):
            if record.get("operation_id") in used:
                raise RecoveryError("BLOCKED")
            used.add(record.get("operation_id"))
            operation = operations.get(record.get("operation_id"), {})
            if (operation.get("agent") != "analysis" or operation.get("state") != "completed"
                    or operation.get("result", {}).get("content") != record.get("response")
                    or digest(operation.get("result")) != operation.get("result_hash")):
                raise RecoveryError("BLOCKED")
            scope = checkpoint.get("analysis_stages", {}).get(record["operation_id"], {})
            if any(scope.get(k) != record.get(k) for k in (
                    "stage_id", "batch_id", "evidence_hash", "evidence_bundle_id", "workflow_id", "agent_type")):
                raise RecoveryError("BLOCKED")
            if (record.get("evidence_hash") != bundle.content_hash
                    or record.get("evidence_bundle_id") != bundle.evidence_bundle_id
                    or record.get("config_fingerprint") != checkpoint["config_fingerprint"]
                    or record.get("request_hash") != operation["request_hash"]):
                raise RecoveryError("BLOCKED")
            parsed = MedicalStructuredOutputHandler(enabled=True).process(
                record["response"], ResearchReport, attempt_id=record["attempt_id"])
            if (parsed.original_sha256 != record["response_sha256"]
                    or parsed.candidate_sha256 != record["candidate_sha256"]
                    or canonical(parsed.events) != canonical(record["processing"])):
                raise RecoveryError("BLOCKED")
            if index == len(records) - 1 and (parsed.error_code or record["final_status"] != "validated"):
                raise RecoveryError("BLOCKED")
            if index == 0 and len(records) == 2 and not analysis_regeneration_allowed(parsed):
                raise RecoveryError("BLOCKED")
            if index == 1:
                grant = checkpoint.get("analysis_regeneration", {})
                if (grant.get("operation_id") != record["operation_id"]
                        or grant.get("parent_operation_id") != records[0]["operation_id"]
                        or record.get("parent_operation_id") != records[0]["operation_id"]
                        or grant.get("stage_id") != record["stage_id"]
                        or grant.get("state") != "COMPLETED" or grant.get("business_status") != "validated"):
                    raise RecoveryError("BLOCKED")
        if attempt.get("response") != records[-1]["response"]:
            raise RecoveryError("BLOCKED")
        stage_id = records[-1]["stage_id"]
        if stage_id in accepted or attempt.get("stage") != stage_id:
            raise RecoveryError("BLOCKED")
        if stage_id.startswith("map:"):
            from harness.agents.analysis_batches import validate_coverage
            ids = progress["planned_batches"][records[-1]["batch_id"] - 1]
            docs = [d for d in bundle.documents if d["pmid"] in ids]
            view = bundle.model_copy(update=dict(documents=docs, pmids=ids, document_count=len(docs)))
            validate_coverage(parsed.value, view, {})
        accepted[records[-1]["stage_id"]] = parsed.value.model_dump()
    if not enabled:
        return
    if used != {k for k, op in operations.items() if op["agent"] == "analysis" and op["kind"] == "model"}:
        raise RecoveryError("BLOCKED")
    if "ordinary" in accepted:
        if set(accepted) != {"ordinary"}:
            raise RecoveryError("BLOCKED")
        expected = accepted["ordinary"]
    else:
        from harness.agents.analysis_batches import aggregate_reports
        leaves = [accepted[f"map:{i+1}"] for i in range(len(progress["planned_batches"]))]
        expected_stages = {f"map:{i+1}" for i in range(len(leaves))}
        if progress["aggregation"]["mode"] == "model_synthesis":
            expected_stages.add("synthesis")
        elif progress["aggregation"]["mode"] != "lossless_local":
            raise RecoveryError("BLOCKED")
        if set(accepted) != expected_stages:
            raise RecoveryError("BLOCKED")
        if leaves != progress.get("partial_reports"):
            raise RecoveryError("BLOCKED")
        ids = progress["processed_pmids"]
        docs = [d for d in bundle.documents if d["pmid"] in ids]
        view = bundle.model_copy(update=dict(documents=docs, pmids=ids, document_count=len(docs)))
        expected = (aggregate_reports(leaves, view, {}) if progress["aggregation"]["mode"] == "lossless_local"
                    else accepted["synthesis"])
        if progress.get("excluded_pmids"):
            expected["limitations"].append(
                f'{len(progress["excluded_pmids"])} candidate documents were excluded by Research/Review batch validation; '
                'this synthesis covers only the validated subset. See paper_coverage for stage-specific exclusions.')
    notes = [n for batch in review["reviews"] for n in batch["non_blocking_notes"]]
    expected["review_notes"] = notes
    for note in notes:
        limitation = f'PMID {note["pmid"]}: {note["reason"]}'
        if limitation not in expected["limitations"]:
            expected["limitations"].append(limitation)
    if expected != output:
        raise RecoveryError("BLOCKED")
