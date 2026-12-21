"""Opt-in adapters. Not installed into production agents or workflow jobs."""
from datetime import UTC, datetime

from harness.core.context import ToolResult
from harness.orchestrator.evidence import EvidenceError, canonical
from harness.tools.pubmed import PubMedSearchTool


class PubMedEvidenceTool:
    name = "pubmed_evidence"
    description = "Persist full PubMed metadata/abstracts, returning only a verified evidence reference."
    input_schema = PubMedSearchTool.input_schema
    timeout_seconds = 50.0

    def __init__(self, store, *, tenant_id, workflow_id, search_tool=None):
        # Bind scope in trusted application code, never from tool arguments.
        self.store, self.tenant_id, self.workflow_id = store, tenant_id, workflow_id
        self.search_tool = search_tool if search_tool is not None else PubMedSearchTool()

    async def execute(self, ctx, args):
        if ctx.tenant_id != self.tenant_id or ctx.metadata.get("workflow_id") != self.workflow_id:
            return ToolResult(data=None, error="SCOPE_MISMATCH")
        from harness.orchestrator.medical_recovery import ACTIVE_RECOVERY
        recovery = ACTIVE_RECOVERY.get()
        if recovery is not None:
            return await recovery.call("research", "pubmed", 1, args,
                lambda: self._retrieve_and_save(ctx, args))
        return await self._retrieve_and_save(ctx, args)

    async def _retrieve_and_save(self, ctx, args):
        result = await self.search_tool.execute(ctx, args)
        if result.is_error:
            return result
        try:
            data = result.data
            if data["status"] not in {"ok", "partial", "no_results"} or result.metadata.get("truncated"):
                raise EvidenceError("INVALID_SEARCH_RESULT")
            documents = data["records"]
            retrieval = dict(retrieved_pmids=data["pmids"],
                fetched_pmids=[d["pmid"] for d in documents if d["title"] and d["abstract"]],
                excluded_pmids=[d["pmid"] for d in documents if not d["title"] or not d["abstract"]],
                missing_pmids=data["missing_pmids"], rounds=data.get("search_rounds", []),
                expansion_reason=data.get("expansion_reason"))
            # Opt-in target workflows analyse only complete metadata/abstracts.
            # Preserve the full retrieved/missing sets separately; never fabricate.
            targeted = args.get("target_papers") is not None
            if targeted:
                documents = [d for d in documents if d["title"] and d["abstract"]]
            retrieved_at = max((d["retrieved_at"] for d in documents), default=datetime.now(UTC).isoformat())
            ref = await self.store.save_bundle(tenant_id=self.tenant_id, workflow_id=self.workflow_id,
                query=args["query"], retrieved_at=retrieved_at, documents=documents,
                pmids=[d["pmid"] for d in documents] if targeted else data["pmids"],
                missing_pmids=[] if targeted else data["missing_pmids"])
            retrieval["evidence_saved_pmids"] = [d["pmid"] for d in documents]
            return ToolResult(data={"status": data["status"], "evidence_reference": ref.model_dump()},
                              metadata={"paper_retrieval": retrieval})
        except EvidenceError as exc:
            return ToolResult(data=None, error=str(exc))
        except (KeyError, TypeError):
            return ToolResult(data=None, error="INVALID_SEARCH_RESULT")


async def review_evidence_batches(store, *, tenant_id, workflow_id, reference, max_chars=16000, max_documents=20):
    """Load verified evidence using server-owned scope; prepare bounded JSON inputs.

No model is called. Character budget is NOT a model token budget. Each document
is kept whole; oversized single documents fail explicitly. Caller must apply its
model tokenizer/budget and track every batch before claiming a complete review.
Do not return these batches through ToolRegistry's 8000-character text channel.
"""
    if type(max_chars) is not int or max_chars < 1 or type(max_documents) is not int or not 1 <= max_documents <= 20:
        raise EvidenceError("INVALID_BATCH_LIMIT")
    bundle = await store.load_bundle(tenant_id=tenant_id, workflow_id=workflow_id, reference=reference)
    batches, documents = [], []
    def pack(docs):
        return {"evidence_reference": bundle.reference().model_dump(),
                "missing_pmids": bundle.missing_pmids, "documents": docs,
                "content_type": "pubmed_metadata_and_abstracts", "untrusted_source_data": True}
    for document in bundle.documents:
        if len(canonical(pack([document]))) > max_chars:
            raise EvidenceError("DOCUMENT_EXCEEDS_CONTEXT_BUDGET")
        if documents and (len(documents) >= max_documents or len(canonical(pack(documents + [document]))) > max_chars):
            batches.append(pack(documents))
            documents = []
        documents.append(document)
    batches.append(pack(documents))
    if any(len(canonical(batch)) > max_chars for batch in batches):
        raise EvidenceError("REFERENCE_EXCEEDS_CONTEXT_BUDGET")
    return batches
