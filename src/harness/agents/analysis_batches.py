"""Bounded evidence maps followed by size-aware report aggregation.

Every selected abstract enters a validated partial report. A final model may
synthesize the reports only when the complete input fits. Otherwise a lossless
local reducer retains every finding and caveat without another model request.
Neither path truncates original abstracts; provenance stays in storage.
"""
import json
import hashlib

from harness.core.context import LLMResponse
from harness.orchestrator.evidence import EvidenceError, canonical
from harness.tools.pubmed_evidence import review_evidence_batches
from harness.agents.analysis_agent import ResearchReport, validate_report_evidence


def validate_coverage(report, bundle, progress):
    validate_report_evidence(report, bundle, progress)
    covered = {p for f in report.evidence_summary for p in f.pmids}
    if covered != set(bundle.pmids):
        raise EvidenceError("ANALYSIS_SUMMARY_COVERAGE")
    if not all(s.strip() for s in report.limitations):
        raise EvidenceError("REPORT_MISSING_LIMITATIONS")


def context_bytes(payload, system):
    """Conservative serialized UTF-8 size, NOT a tokenizer or usage counter."""
    return len(canonical([{"role": "user", "content": canonical(payload)}]).encode()) + len(system.encode()) + 512


def aggregate_reports(reports, bundle, progress):
    """Lossless local reduction of validated leaves; no new medical inference.

    Unlike another LLM summarization tier, this retains every finding, caveat,
    and conclusion verbatim. It does not require an ever-growing model input.
    Full leaf outputs and their operation IDs remain in the Analysis journal.
    """
    expected = []
    for value in reports:
        report = ResearchReport.model_validate(value)
        ids = report.included_pmids
        documents = [d for d in bundle.documents if d['pmid'] in ids]
        view = bundle.model_copy(update=dict(documents=documents, pmids=[d['pmid'] for d in documents], document_count=len(documents)))
        validate_coverage(report, view, progress)
        expected.extend(ids)
    if expected != bundle.pmids or len(set(expected)) != len(expected):
        raise EvidenceError("ANALYSIS_MAP_COVERAGE")
    result = dict(research_question=bundle.query, search_source="pubmed",
                  evidence_scope="metadata_and_abstracts", included_pmids=list(bundle.pmids),
                  references=[{k: d[k] for k in ('pmid', 'title', 'doi')} for d in bundle.documents])
    for category in ('evidence_summary', 'supported_findings', 'uncertain_findings', 'disputed_findings', 'limitations'):
        result[category] = [item for report in reports for item in report[category]]
    result['limitations'].append(
        'Final aggregation is a lossless concatenation of validated batch analyses, not a model-generated cross-batch synthesis. '
        'Batch-local statements and possible contradictions are retained; no pooled effect or cross-study ranking is inferred.')
    result['conclusion'] = '\n\n'.join(
        f"Batch {i + 1} (PMIDs {', '.join(report['included_pmids'])}):\n{report['conclusion']}"
        for i, report in enumerate(reports))
    validate_coverage(ResearchReport.model_validate(result), bundle, progress)
    return result


async def complete_analysis_batches(agent, ctx):
    agent._pubmed_active = True
    binding = agent._pubmed_binding
    if ctx.tenant_id != binding["tenant_id"] or ctx.metadata.get("workflow_id") != binding["workflow_id"]:
        raise EvidenceError("ANALYSIS_CONTEXT_NOT_BOUND")
    progress = dict(complete=False, processed_pmids=[], mapped_pmids=[], batches=[])
    inputs = outputs = 0
    provider = model = ""
    result = {}
    try:
        ref = ctx.metadata["evidence_reference"]
        if ref != binding["reference"]():
            raise EvidenceError("EVIDENCE_REFERENCE_MISMATCH")
        bundle = await binding["store"].load_bundle(tenant_id=ctx.tenant_id,
            workflow_id=binding["workflow_id"], reference=ref)
        pmids = [d["pmid"] for d in bundle.documents]
        research, review = (json.loads(ctx.metadata[k + "_output"]) for k in ("research", "review"))
        original_bundle = bundle
        if binding.get("batch_isolation"):
            from harness.agents.batch_scope import verify_review, view
            docs = verify_review(research, review, ctx.metadata["research_progress"],
                                 ctx.metadata["review_progress"], bundle)
            bundle = view(bundle, docs)
            pmids = bundle.pmids
            research = {**research, "processed_pmids": pmids,
                        "analyses": [a for a in research["analyses"] if a["pmid"] in pmids]}
            progress.update(batch_isolation_version=1, evidence_reference=ref,
                            input_pmids=pmids, excluded_pmids=[p for p in original_bundle.pmids if p not in pmids])
        from harness.agents.pubmed_workflow import build_review_request
        _, verified = build_review_request(
            {"documents": bundle.documents, "evidence_reference": original_bundle.reference().model_dump()},
            research["analyses"], progress, recover=True)
        research = {**research, "analyses": verified["research_analyses"]}
        checked = ctx.metadata["review_progress"]
        for value in (research, review, checked):
            if (not value.get("complete") or value.get("error") or value.get("citation_errors")
                    or value.get("flagged_pmids") or value.get("processed_pmids") != pmids):
                raise EvidenceError("REVIEW_NOT_VERIFIED")
        if (not pmids or bundle.missing_pmids or review.get("decision") != "approved"
                or checked.get("decision") != "approved"
                or any(r.get("status") != "approved" or r.get("blocking_issues") or r.get("needs_clarification") for r in review["reviews"])
                or [p for r in review["reviews"] for p in r["reviewed_pmids"]] != pmids):
            raise EvidenceError("REVIEW_NOT_VERIFIED")
        batches = await review_evidence_batches(binding["store"], tenant_id=ctx.tenant_id,
            workflow_id=binding["workflow_id"], reference=ref, max_chars=12000, max_documents=2)
        if binding.get("batch_isolation"):
            batches = [{**b, "documents": [d for d in b["documents"] if d["pmid"] in pmids]} for b in batches]
            batches = [b for b in batches if b["documents"]]
        if len(batches) > 20:
            raise EvidenceError("MODEL_CALL_LIMIT")
        progress["planned_batches"] = [[d["pmid"] for d in b["documents"]] for b in batches]
        await binding["persist"]("analysis", progress)
        system = agent.build_system_prompt(ctx) + (
            " Every supplied PMID must occur in evidence_summary, with study design and limitations where available."
            " Keep quotes verbatim if used. Distinguish missing outcomes from null effects.")

        async def generate(payload, trusted, limit, stage):
            nonlocal inputs, outputs, provider, model
            messages = [{"role": "user", "content": canonical(payload)}]
            measured_bytes = context_bytes(payload, system)
            if measured_bytes > 58000:
                progress['context_block'] = dict(stage=stage, serialized_input_bytes=measured_bytes, limit_bytes=58000, sent=False)
                raise EvidenceError("ANALYSIS_CONTEXT_BUDGET")
            if inputs + outputs + 80000 + limit > ctx.max_tokens:
                raise EvidenceError("ANALYSIS_TOTAL_BUDGET")
            await agent._check_cancelled(ctx)
            await agent._check_cost_budget(ctx)
            attempt = dict(stage=stage, pmids=trusted.pmids, status="reserved", output_limit=limit,
                           serialized_input_bytes=measured_bytes)
            progress["batches"].append(attempt)
            await binding["persist"]("analysis", progress)
            structured = binding.get("analysis_structured")
            if structured and structured.get("enabled"):
                from harness.agents.analysis_structured_output import stage_scope
                batch_id = int(stage.split(":")[1]) if stage.startswith("map:") else len(batches) + 1
                stage_scope(agent, original_bundle, stage, batch_id)
            try:
                response = await agent._llm_router.complete(messages=messages, system=system, tools=None,
                    max_tokens=limit, tenant_id=ctx.tenant_id, skip_cache=True)
            finally:
                attempt["model_operation_id"] = getattr(agent, "_last_model_operation_id", None)
            inputs += response.input_tokens
            outputs += response.output_tokens
            provider, model = response.provider, response.model
            attempt.update(status="response_received", response=response.content,
                input_tokens=response.input_tokens, output_tokens=response.output_tokens)
            await binding["persist"]("analysis", progress)
            if not (structured and structured.get("enabled")) and (
                    response.tool_calls or response.output_tokens >= limit or inputs + outputs > ctx.max_tokens):
                raise EvidenceError("ANALYSIS_RESPONSE_BUDGET_OR_TOOLS")
            if structured and structured.get("enabled"):
                from harness.agents.analysis_structured_output import process_analysis_response
                usage = [inputs, outputs]
                try:
                    report = await process_analysis_response(agent, ctx, response, messages=messages, system=system,
                        limit=limit, bundle=original_bundle, progress=progress, attempt=attempt,
                        usage=usage, validate=lambda value: validate_coverage(value, trusted, progress))
                finally:
                    inputs, outputs = usage
            else:
                if agent._safety_pipeline:
                    guard = await agent._safety_pipeline.check_output({"content": response.content})
                    if getattr(guard, "blocked", False):
                        raise EvidenceError("BATCH_OUTPUT_BLOCKED")
                report = ResearchReport.model_validate_json(response.content)
                validate_coverage(report, trusted, progress)
            attempt["status"] = "validated"
            await binding["persist"]("analysis", progress)
            return report.model_dump()

        reports = []
        for index, batch in enumerate(batches):
            ids = [d["pmid"] for d in batch["documents"]]
            # Internal validation view only. It is never stored/published as an EvidenceBundle.
            view = bundle.model_copy(update=dict(documents=batch["documents"], pmids=ids, document_count=len(ids)))
            audits = []
            for audit in review["reviews"]:
                reviewed = [p for p in audit["reviewed_pmids"] if p in ids]
                if reviewed:
                    audits.append({**audit, "reviewed_pmids": reviewed,
                        **{k: [n for n in audit[k] if n["pmid"] in ids]
                           for k in ("blocking_issues", "non_blocking_notes", "needs_clarification")}})
            payload = dict(evidence=dict(query=bundle.query, documents=batch["documents"]),
                research=[a for a in research["analyses"] if a["pmid"] in ids], review=audits)
            reports.append(await generate(payload, view, 4096, f"map:{index + 1}"))
            progress['partial_reports'] = list(reports)
            progress["mapped_pmids"].extend(ids)
            await binding["persist"]("analysis", progress)
        if progress["mapped_pmids"] != pmids:
            raise EvidenceError("ANALYSIS_MAP_COVERAGE")
        # Final synthesis receives every validated map result and all trusted reference
        # metadata. Original abstracts are preserved in the bundle and map inputs.
        notes = [n for audit in review["reviews"] for n in audit["non_blocking_notes"]]
        final = dict(evidence=dict(query=bundle.query,
            documents=[{k: d[k] for k in ("pmid", "title", "doi")} for d in bundle.documents]),
            validated_partial_reports=reports, review_notes=notes,
            scope="Synthesis of all validated abstract-level partial reports. Full abstracts were checked in each map; no full-text verification.")
        final_bytes = context_bytes(final, system)
        progress['aggregation'] = dict(input_report_hashes=[hashlib.sha256(canonical(r).encode()).hexdigest() for r in reports],
            input_pmids=list(pmids), serialized_input_bytes=final_bytes, limit_bytes=58000)
        if final_bytes > 58000:
            # Never truncate evidence, increase provider limits, or create extra
            # paid reduction calls. A deterministic final report keeps ALL leaves.
            await agent._check_cancelled(ctx)
            result = aggregate_reports(reports, bundle, progress)
            progress['aggregation'].update(mode='lossless_local', model_call=False)
        else:
            result = await generate(final, bundle, 8192, "synthesis")
            progress['aggregation'].update(mode='model_synthesis', model_call=True)
        result["review_notes"] = notes
        if progress.get("excluded_pmids"):
            result["limitations"].append(
                f'{len(progress["excluded_pmids"])} candidate documents were excluded by Research/Review batch validation; '
                'this synthesis covers only the validated subset. See paper_coverage for stage-specific exclusions.')
        for note in notes:
            limitation = f'PMID {note["pmid"]}: {note["reason"]}'
            if limitation not in result["limitations"]:
                result["limitations"].append(limitation)
        progress.update(complete=True, processed_pmids=pmids, partial_reports=reports)
    except EvidenceError as exc:
        result = dict(error=str(exc))
    except (ValueError, TypeError, KeyError):
        result = dict(error="INVALID_ANALYSIS_REPORT")
    except Exception as exc:
        result = dict(error="ANALYSIS_EXECUTION_FAILED")
        progress["error_type"] = type(exc).__name__
    progress.update(error=result.get("error"), input_tokens=inputs, output_tokens=outputs)
    if progress["error"] and progress["batches"]:
        attempt = progress["batches"][-1]
        if attempt["status"] != "validated":
            attempt.update(status="rejected" if attempt["status"] == "response_received" else "outcome_unresolved", error=progress["error"])
    await binding["persist"]("analysis", progress)
    return LLMResponse(content=canonical(result), input_tokens=inputs, output_tokens=outputs,
        provider=provider, model=model)
