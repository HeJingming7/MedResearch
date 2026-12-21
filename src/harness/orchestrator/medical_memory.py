"""Independent medical research records, never an authoritative fact store.

All identities and structured reviews must come from trusted application code.
No constructors connect to services or load Settings. Caller owns session Redis.
"""
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time

from harness.memory.session_memory import SessionMemory
from harness.memory.backends.chroma import ChromaVectorStore
from harness.memory.embedder import FastEmbedEmbedder
from harness.memory.local_embedding_model import verify_model, MODEL
from harness.orchestrator.pdf_evidence import canonical, digest
from harness.orchestrator.medical_bm25_index import verified_hit


def identity(*values):
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("TRUSTED_IDENTITY_REQUIRED")
    return digest(canonical(list(values)))


class MedicalSources:
    def __init__(self, pdf_store, pubmed_store=None):
        self.pdf = pdf_store
        self.pubmed = pubmed_store

    async def load(self, tenant_id, source):
        if source["kind"] == "pdf":
            return verified_hit(self.pdf, tenant_id, source["reference"], 0)["text"]
        if source["kind"] == "pubmed" and self.pubmed is not None:
            bundle = await self.pubmed.load_bundle(tenant_id=tenant_id,
                workflow_id=source["reference"]["workflow_id"], reference=source["reference"])
            return canonical(bundle.documents)
        raise ValueError("SOURCE_UNAVAILABLE")


class MedicalSession:
    """Workflow-isolated session; reject at capacity, never evict evidence.

    TTL slides on append/close. Expiration ends the session; initialize explicitly
    to begin another lifecycle. A single instance serializes local append calls.
    Multiple writers across processes are not supported in this phase.
    """
    def __init__(self, redis, tenant_id, session_id, workflow_id, *, ttl=86400,
                 max_items=100, max_bytes=100_000, clock=time.time):
        identity(tenant_id, session_id, workflow_id)
        if min(ttl, max_items, max_bytes) <= 0:
            raise ValueError("INVALID_SESSION_LIMITS")
        self.scope = dict(tenant_id=tenant_id, session_id=session_id, workflow_id=workflow_id)
        self.native = SessionMemory(redis, identity(tenant_id), identity(session_id, workflow_id), ttl)
        self.max_items, self.max_bytes = max_items, max_bytes
        self.clock, self.ttl = clock, ttl
        self.lock = asyncio.Lock()

    async def initialize(self):
        async with self.lock:
            existing = await self.native.recall("medical_session")
            if existing is None or existing["expires_at"] <= self.clock():
                await self.native.remember("medical_session", {**self.scope, "state": "open", "items": [],
                                                               "expires_at": self.clock() + self.ttl})

    async def read(self):
        value = await self.native.recall("medical_session")
        if value is None:
            raise ValueError("SESSION_MISSING_OR_EXPIRED")
        if value["expires_at"] <= self.clock():
            raise ValueError("SESSION_EXPIRED")
        if any(value[k] != v for k, v in self.scope.items()):
            raise ValueError("SESSION_SCOPE_MISMATCH")
        return value

    async def append(self, kind, content, *, sources=None):
        if kind not in {"user_input", "model_generated", "task_progress", "handoff", "evidence_reference", "human_review"}:
            raise ValueError("INVALID_MEMORY_KIND")
        if not isinstance(content, str):
            raise ValueError("CONTENT_MUST_BE_DATA_STRING")
        if kind == "evidence_reference" and not sources:
            raise ValueError("EVIDENCE_REFERENCE_REQUIRED")
        async with self.lock:
            value = await self.read()
            if value["state"] != "open":
                raise ValueError("SESSION_CLOSED")
            value["items"].append({"kind": kind, "content": content, "sources": sources or [],
                                   "provenance": "caller_supplied_not_source_verification"})
            value["expires_at"] = self.clock() + self.ttl
            if len(value["items"]) > self.max_items or len(canonical(value).encode()) > self.max_bytes:
                raise ValueError("SESSION_CAPACITY_EXCEEDED")
            await self.native.remember("medical_session", value)

    async def close(self):
        async with self.lock:
            value = await self.read()
            value["state"] = "closed"
            value["expires_at"] = self.clock() + self.ttl
            await self.native.remember("medical_session", value)


class MedicalResearchMemory:
    """Immutable version chain plus mutable lifecycle, local atomic catalog.

    Chroma vectors are a derived index. Orphan vectors from interrupted writes
    are excluded by the catalog. Prior versions remain traceable but inactive.
    """
    def __init__(self, root, model_directory, sources, *, clock=time.time):
        self.root = Path(root) / "medical_research_memory"
        manifest = verify_model(model_directory)
        self.model_version = manifest["content_hash"]
        self.embedder = FastEmbedEmbedder(MODEL, local_model_path=str(model_directory), offline=True)
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(Path(model_directory) / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.sources, self.clock, self.stores = sources, clock, {}

    def _scope(self, tenant):
        return self.root / identity(tenant)[:32]

    def _store(self, tenant):
        if tenant not in self.stores:
            self.stores[tenant] = ChromaVectorStore(str(self._scope(tenant) / self.model_version[:32] / "vectors"),
                tenant_id=identity(tenant), embedder=self.embedder, explicit_embeddings_only=True)
        return self.stores[tenant]

    @contextmanager
    def _lock(self, tenant):
        path = self._scope(tenant)
        path.mkdir(parents=True, exist_ok=True)
        lock = path / "catalog.lock"
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        try:
            yield
        finally:
            lock.unlink()

    def _read(self, tenant):
        path = self._scope(tenant) / "catalog.json"
        if not path.exists():
            return {"records": {}, "heads": {}, "lifecycle": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        checksum = data.pop("catalog_hash")
        if digest(canonical(data)) != checksum:
            raise ValueError("MEMORY_CATALOG_HASH_MISMATCH")
        return data

    def _write(self, tenant, data):
        payload = {**data, "catalog_hash": digest(canonical(data))}
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._scope(tenant), delete=False) as stream:
                temp = Path(stream.name)
                stream.write(canonical(payload))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self._scope(tenant) / "catalog.json")
        finally:
            if temp is not None and temp.exists():
                temp.unlink()

    async def remember_review(self, tenant, workflow, series_id, review, sources, *, ttl=2592000):
        identity(tenant, workflow, series_id)
        if (not isinstance(review, dict) or review.get("decision") not in
                {"approved", "rejected", "needs_clarification"} or
                not isinstance(review.get("assessment"), str) or not review["assessment"].strip() or not sources or ttl <= 0):
            raise ValueError("STRUCTURED_REVIEW_REQUIRED")
        # Preserve supplied structured review; no model summarization or fact promotion.
        body = json.loads(canonical({"tenant_id": tenant, "source_workflow": workflow,
            "series_id": series_id, "review": review, "sources": sources, "ttl": ttl,
            "record_type": "research_record", "evidence_status": "historical_lead_unverified"}))
        for source in sources:
            await self.sources.load(tenant, source)
        text = review["assessment"]
        if len(self.tokenizer.encode(text).ids) > 512:
            raise ValueError("MEMORY_EMBEDDING_TOKEN_LIMIT")
        with self._lock(tenant):
            data = self._read(tenant)
            previous = data["heads"].get(series_id)
            if previous and data["records"][previous]["body"] == body:
                return data["records"][previous]
            number = data["records"][previous]["version"] + 1 if previous else 1
            record_id = digest(canonical({"body": body, "previous": previous, "version": number}))
            record = {"memory_id": record_id, "version": number, "previous_id": previous,
                      "created_at": self.clock(), "expires_at": self.clock() + ttl, "body": body,
                      "model_version": self.model_version}
            record["record_hash"] = digest(canonical(record))
            await self._store(tenant).upsert(record_id, text,
                {"tenant_id": tenant, "record_hash": record["record_hash"],
                 "record_type": "research_record", "model_version": self.model_version})
            data["records"][record_id] = record
            data["heads"][series_id] = record_id
            data["lifecycle"][record_id] = "active"
            if previous:
                data["lifecycle"][previous] = "superseded"
            self._write(tenant, data)
            return record

    async def get(self, tenant, memory_id):
        data = self._read(tenant)
        record = data["records"][memory_id]
        if record["body"]["tenant_id"] != tenant:
            raise ValueError("MEMORY_TENANT_MISMATCH")
        raw = {k: v for k, v in record.items() if k != "record_hash"}
        if digest(canonical(raw)) != record["record_hash"]:
            raise ValueError("MEMORY_RECORD_HASH_MISMATCH")
        if data["lifecycle"][memory_id] != "active" or record["expires_at"] <= self.clock():
            raise ValueError("MEMORY_INACTIVE")
        for source in record["body"]["sources"]:
            await self.sources.load(tenant, source)
        return record

    def retire(self, tenant, memory_id, status="withdrawn"):
        if status not in {"withdrawn", "invalidated"}:
            raise ValueError("INVALID_LIFECYCLE")
        with self._lock(tenant):
            data = self._read(tenant)
            if memory_id not in data["records"]:
                raise KeyError("MEMORY_NOT_FOUND")
            data["lifecycle"][memory_id] = status
            self._write(tenant, data)

    async def recall(self, tenant, query, top_k=5):
        if not isinstance(query, str) or not query.strip() or type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("INVALID_MEMORY_QUERY")
        if len(self.tokenizer.encode(query).ids) > 512:
            raise ValueError("MEMORY_EMBEDDING_TOKEN_LIMIT")
        with self._lock(tenant):
            data = self._read(tenant)
            if not data["records"]:
                return {"results": [], "excluded": []}
            store = self._store(tenant)
            count = await store.count()
            hits = await store.query(query, k=count) if count else []
            results, excluded = [], []
            indexed_ids = {hit.id for hit in hits}
            excluded.extend({"memory_id": key, "reason": "MODEL_OR_INDEX_UNAVAILABLE"}
                            for key in data["records"] if key not in indexed_ids)
            for hit in sorted(hits, key=lambda h: (-h.score, h.id)):
                try:
                    record = await self.get(tenant, hit.id)
                    expected = {"tenant_id": tenant, "record_hash": record["record_hash"],
                                "record_type": "research_record", "model_version": self.model_version}
                    if hit.metadata != expected or record["model_version"] != self.model_version:
                        raise ValueError("MEMORY_VECTOR_MISMATCH")
                except Exception as exc:
                    excluded.append({"memory_id": hit.id, "reason": "INACTIVE_OR_SOURCE_UNAVAILABLE",
                                     "exception_type": type(exc).__name__})
                    continue
                results.append({"record": record, "score": hit.score,
                                "status": "historical_lead_unverified"})
            return {"results": results[:top_k], "excluded": excluded}

    async def close(self):
        for store in self.stores.values():
            await store.close()
