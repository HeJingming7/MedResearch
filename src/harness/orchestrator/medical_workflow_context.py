"""Opt-in server-owned integration, not a model-selectable tool or storage path."""
import os
from pathlib import Path

from harness.orchestrator.evidence import EvidenceError
from harness.orchestrator.pdf_evidence import PDFEvidenceStore, canonical, digest
from harness.orchestrator.medical_memory import MedicalSources, MedicalSession, MedicalResearchMemory
from harness.orchestrator.medical_context import MedicalContextBuilder, token_estimate

FLAGS = ("enable_pdf_retrieval", "enable_research_memory", "enable_medical_context")
PATHS = ("pdf_evidence_root", "pdf_index_root", "bm25_root", "memory_root", "model_directory")


def server_policy():
    """Read current process env only. Never read .env or accept client paths."""
    config = {}
    for flag in FLAGS:
        raw = os.environ.get("HARNESS_MEDICAL_" + flag.upper(), "false").lower()
        if raw not in {"true", "false", "1", "0"}:
            raise ValueError("INVALID_MEDICAL_FLAG")
        config[flag] = raw in {"true", "1"}
    if not any(config.values()):
        return {}, {}
    config["context_budget"] = int(os.environ.get("HARNESS_MEDICAL_CONTEXT_BUDGET", "4000"))
    config["retrieval_mode"] = os.environ.get("HARNESS_MEDICAL_RETRIEVAL_MODE", "hybrid")
    if not 128 <= config["context_budget"] <= 16000 or config["retrieval_mode"] not in {"dense", "bm25", "hybrid"}:
        raise ValueError("INVALID_MEDICAL_CONFIGURATION")
    for name in PATHS:
        value = os.environ.get("HARNESS_MEDICAL_" + name.upper(), "")
        config[name] = str(Path(value).resolve()) if value else None
    snapshot = {key: config[key] for key in FLAGS}
    snapshot["policy_hash"] = digest(canonical(config))
    return snapshot, config


class WorkflowMedicalContext:
    def __init__(self, workflow, redis, evidence_store, persist):
        self.workflow, self.redis, self.evidence_store, self.persist = workflow, redis, evidence_store, persist
        self.audit = {"status": "pending", "requests": [], "memory_write": "not_requested"}
        self.memory = self.dense = self.session = None
        self.loaded = False
        self.candidates, self.memory_ids = [], []

    async def initialize(self):
        snapshot, self.config = server_policy()
        if snapshot != self.workflow.medical_enhancements:
            await self.fail("configuration", "MEDICAL_POLICY_MISMATCH")
        if self.workflow.mode != "pubmed":
            await self.fail("configuration", "MEDICAL_REQUIRES_PUBMED")
        self.session = MedicalSession(self.redis, self.workflow.tenant_id, self.workflow.workflow_id,
                                      self.workflow.workflow_id)
        await self.session.initialize()
        self.sources = MedicalSources(PDFEvidenceStore(self.config["pdf_evidence_root"] or "."), self.evidence_store)
        if self.config["enable_research_memory"]:
            try:
                for key in ("pdf_evidence_root", "memory_root", "model_directory"):
                    if not self.config[key]:
                        raise ValueError("MISSING_SERVER_PATH")
                self.memory = MedicalResearchMemory(self.config["memory_root"], self.config["model_directory"], self.sources)
            except Exception:
                await self.fail("memory", "MEDICAL_MEMORY_INITIALIZATION_FAILED")
        self.audit["status"] = "initialized"
        await self.persist("enhancements", self.audit)

    async def fail(self, stage, code):
        self.audit.update(status="failed", stage=stage, error=code)
        await self.persist("enhancements", self.audit)
        raise EvidenceError(code)

    async def augment(self, ctx, batch, reference):
        if ctx.tenant_id != self.workflow.tenant_id or ctx.metadata["workflow_id"] != self.workflow.workflow_id:
            await self.fail("identity", "MEDICAL_SCOPE_MISMATCH")
        question = ctx.metadata["query"]
        if not self.loaded:
            await self.session.append("user_input", question)
            if self.config["enable_pdf_retrieval"]:
                try:
                    from harness.orchestrator.medical_pdf_index import MedicalPDFIndex
                    from harness.orchestrator.medical_bm25_index import MedicalBM25Index
                    from harness.orchestrator.medical_hybrid_retrieval import MedicalHybridRetrieval
                    for key in ("pdf_evidence_root", "pdf_index_root", "bm25_root", "model_directory"):
                        if not self.config[key]:
                            raise ValueError("MISSING_SERVER_PATH")
                    self.dense = MedicalPDFIndex(self.sources.pdf, self.config["pdf_index_root"], self.config["model_directory"])
                    sparse = MedicalBM25Index(self.sources.pdf, self.config["bm25_root"])
                    mode = self.config["retrieval_mode"]
                    for backend in ([self.dense, sparse] if mode == "hybrid" else [self.dense if mode == "dense" else sparse]):
                        if not backend.corpus_snapshot(ctx.tenant_id):
                            raise ValueError("INDEX_MISSING")
                    result = await MedicalHybridRetrieval(self.sources.pdf, self.dense, sparse).retrieve(
                        ctx.tenant_id, question, top_k=3, mode=mode)
                    self.candidates = [{"source": {"kind": "pdf", "reference": hit["reference"], "retrieval_mode": mode},
                                        "important": False} for hit in result["results"]]
                    self.audit["pdf"] = {"status": "ok" if self.candidates else "empty", "mode": mode,
                                         "sources": [item["source"] for item in self.candidates]}
                except Exception as exc:
                    self.audit["failure_source"] = getattr(exc, "details", {}).get("source", "pdf")
                    safe_reasons = {"INDEX_MISSING", "MISSING_SERVER_PATH", "PDF_INDEX_MODEL_MISMATCH",
                                    "PDF_INDEX_NOT_READY", "LOCAL_MODEL_HASH_MISMATCH"}
                    self.audit["reason"] = str(exc) if str(exc) in safe_reasons else (
                        "MISSING_LOCAL_ASSET" if isinstance(exc, FileNotFoundError) else "SOURCE_OR_INDEX_INVALID")
                    await self.fail("pdf", "MEDICAL_PDF_RETRIEVAL_FAILED")
            if self.memory:
                try:
                    recall = await self.memory.recall(ctx.tenant_id, question)
                    self.memory_ids = [hit["record"]["memory_id"] for hit in recall["results"]]
                    self.audit["memory"] = {"status": "ok" if self.memory_ids else "empty",
                                            "included_ids": self.memory_ids, "excluded": recall["excluded"]}
                except Exception:
                    await self.fail("memory", "MEDICAL_MEMORY_RECALL_FAILED")
            self.loaded = True
        # Mandatory PubMed batch is reserved BEFORE optional candidates/memory.
        try:
            package = await MedicalContextBuilder(self.sources, self.memory).build(
                ctx.tenant_id, self.workflow.workflow_id, self.workflow.workflow_id, question,
                {"agent": "research", "status": "running"}, evidence=self.candidates,
                memory_ids=self.memory_ids, budget=self.config["context_budget"],
                required_data={"pubmed_evidence": batch, "pubmed_reference": reference})
        except Exception:
            await self.fail("context", "MEDICAL_CONTEXT_BUILD_FAILED")
        entry = {k: package[k] for k in ("status", "budget", "included", "omitted")}
        actual_input = {"question": question, "evidence": batch, "medical_context": package["payload"]}
        entry["input_hash"] = digest(canonical(actual_input)) if package["payload"] else None
        entry["request_estimated_tokens"] = token_estimate(actual_input)
        if package["payload"] and entry["request_estimated_tokens"] > self.config["context_budget"]:
            package["status"] = entry["status"] = "needs_batch"
            entry["omitted"].append({"reason": "complete_research_request_exceeds_budget",
                                     "sources": [{"kind": "pubmed", "reference": reference}]})
        entry["dispatch"] = "prepared"
        if package["status"] != "ready":
            entry["omitted"].append({"reason": "request_not_dispatched_budget",
                                     "sources": [{"kind": "pubmed", "reference": reference}]})
        self.audit["requests"].append(entry)
        await self.persist("enhancements", self.audit)
        if package["status"] != "ready":
            await self.fail("context", "MEDICAL_CONTEXT_NEEDS_BATCH")
        await self.session.append("task_progress", "research_context_prepared", sources=[{"kind": "pubmed", "reference": reference}])
        return package["payload"]

    async def dispatched(self, index):
        self.audit["requests"][index]["dispatch"] = "sent_to_router"
        self.audit["status"] = "research_request_dispatched"
        await self.persist("enhancements", self.audit)

    async def received(self, index):
        self.audit["requests"][index]["dispatch"] = "response_received"
        await self.persist("enhancements", self.audit)

    async def research_failed(self, code):
        self.audit.update(status="failed", research_error=code)
        await self.persist("enhancements", self.audit)

    async def finish(self):
        if self.memory:
            review = self.workflow.evidence_progress.get("review", {})
            if review.get("decision") != "approved" or not review.get("complete"):
                await self.fail("memory_write", "MEDICAL_REVIEW_NOT_APPROVED")
            try:
                record = await self.memory.remember_review(self.workflow.tenant_id, self.workflow.workflow_id,
                    self.workflow.workflow_id, {"decision": "approved", "assessment": self.workflow.plan["original_task"],
                    "review_progress": review}, [{"kind": "pubmed", "reference": self.workflow.evidence_reference}])
                self.audit["memory_write"] = {"status": "saved", "memory_id": record["memory_id"]}
            except Exception:
                await self.fail("memory_write", "MEDICAL_MEMORY_WRITE_FAILED")
        self.audit["status"] = "completed"
        await self.persist("enhancements", self.audit)

    async def close(self):
        if self.memory:
            await self.memory.close()
        if self.dense:
            await self.dense.close()
        if self.session:
            await self.session.close()
