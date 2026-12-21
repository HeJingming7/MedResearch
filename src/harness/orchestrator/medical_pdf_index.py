"""PDF-only local dense retrieval. Vector text is never trusted as evidence.

Tenant identity is supplied by trusted application context. Callers must not
expose arbitrary tenant selection to an end user. A scope lock serializes local
build/read operations; abandoned locks/builds require explicit operator review.
"""
from __future__ import annotations

from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile

from tokenizers import Tokenizer

from harness.memory.backends.chroma import ChromaVectorStore
from harness.memory.embedder import FastEmbedEmbedder
from harness.memory.local_embedding_model import MODEL, verify_model
from harness.orchestrator.pdf_evidence import PDFEvidenceStore, canonical, digest


class MedicalPDFIndex:
    def __init__(self, evidence: PDFEvidenceStore, index_root: str | Path,
                 model_directory: str | Path):
        self.evidence = evidence
        self.root = Path(index_root)
        manifest = verify_model(model_directory)
        self.model = MODEL
        self.model_version = digest(canonical({"assets": manifest["content_hash"],
                                               "fastembed": version("fastembed"),
                                               "onnxruntime": version("onnxruntime"),
                                               "encoding": "embed-cpu-v1"}))
        self.embedder = FastEmbedEmbedder(MODEL, local_model_path=str(model_directory), offline=True)
        self.tokenizer = Tokenizer.from_file(str(Path(model_directory) / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self._stores = {}

    def _scope(self, tenant_id):
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("TRUSTED_TENANT_REQUIRED")
        return self.root / digest(tenant_id) / self.model_version

    def _store(self, tenant_id):
        if tenant_id not in self._stores:
            self._stores[tenant_id] = ChromaVectorStore(
                path=str(self._scope(tenant_id) / "chroma"),
                tenant_id=digest(tenant_id), embedder=self.embedder,
                explicit_embeddings_only=True)
        return self._stores[tenant_id]

    @contextmanager
    def _lock(self, tenant_id):
        scope = self._scope(tenant_id)
        scope.mkdir(parents=True, exist_ok=True)
        path = scope / "index.lock"
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        try:
            yield
        finally:
            path.unlink()

    def _states(self, tenant_id):
        path = self._scope(tenant_id) / "states.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _write_states(self, tenant_id, states):
        scope = self._scope(tenant_id)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=scope, delete=False) as stream:
                temp = Path(stream.name)
                json.dump(states, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, scope / "states.json")
        finally:
            if temp is not None and temp.exists():
                temp.unlink()

    def _metadata(self, record, chunk):
        return {"tenant_id": record["tenant_id"], "document_id": record["document_id"],
                "file_sha256": record["file_sha256"], "parser_version": record["parser_version"],
                "record_hash": record["record_hash"], "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"], "start_char": chunk["start_char"],
                "end_char": chunk["end_char"], "text_hash": chunk["text_hash"],
                "model": self.model, "model_version": self.model_version}

    def _check_tokens(self, texts):
        # Native chunk sizes are estimates; do not silently truncate actual input.
        if any(len(self.tokenizer.encode(text).ids) > 512 for text in texts):
            raise ValueError("EMBEDDING_TOKEN_LIMIT_EXCEEDED")

    async def _verify_vectors(self, store, record):
        collection = await store._ensure_collection()
        data = collection.get(where={"document_id": record["document_id"]},
                              include=["metadatas"])
        actual = dict(zip(data["ids"], data["metadatas"]))
        expected = {c["chunk_id"]: self._metadata(record, c) for c in record["chunks"]}
        if actual != expected:
            raise ValueError("PDF_VECTOR_METADATA_MISMATCH")

    async def index_document(self, tenant_id: str, document_id: str) -> dict:
        with self._lock(tenant_id):
            states = self._states(tenant_id)
            old = states.get(document_id)
            if old and old["status"] in {"building", "failed"}:
                raise ValueError("INDEX_REQUIRES_OPERATOR_REVIEW")
            # Missing/corrupt source never gets a success state.
            record = self.evidence.load(tenant_id, document_id)
            if record["status"] != "complete" or not record["chunks"]:
                raise ValueError("PDF_NOT_COMPLETELY_PARSED")
            store = self._store(tenant_id)
            if old:
                if old["record_hash"] != record["record_hash"]:
                    raise ValueError("PDF_INDEX_SOURCE_CONFLICT")
                await self._verify_vectors(store, record)
                return old
            state = {"status": "building", "record_hash": record["record_hash"],
                     "model": self.model, "model_version": self.model_version,
                     "chunk_count": len(record["chunks"]), "error": None}
            states[document_id] = state
            self._write_states(tenant_id, states)
            try:
                texts = [c["text"] for c in record["chunks"]]
                self._check_tokens(texts)
                vectors = await self.embedder.embed(texts)
                if len(vectors) != len(texts) or any(len(v) != 384 for v in vectors):
                    raise ValueError("EMBEDDING_DIMENSION_MISMATCH")
                for chunk, vector in zip(record["chunks"], vectors):
                    await store.upsert(chunk["chunk_id"], chunk["text"], self._metadata(record, chunk), vector)
                await self._verify_vectors(store, record)
                state["status"] = "ready"
                self._write_states(tenant_id, states)
            except Exception:
                state.update(status="failed", error="PDF_INDEX_BUILD_FAILED")
                self._write_states(tenant_id, states)
                raise
            return state

    async def retrieve(self, tenant_id: str, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("EMPTY_QUERY")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("INVALID_TOP_K")
        self._check_tokens([query])
        with self._lock(tenant_id):
            states = self._states(tenant_id)
            if any(s["status"] != "ready" for s in states.values()):
                raise ValueError("PDF_INDEX_NOT_READY")
            if not states:
                return []
            store = self._store(tenant_id)
            records = {}
            for document_id, state in states.items():
                record = self.evidence.load(tenant_id, document_id)
                if record["record_hash"] != state["record_hash"]:
                    raise ValueError("PDF_INDEX_SOURCE_CONFLICT")
                await self._verify_vectors(store, record)
                records[document_id] = record
            # Small local corpora: retrieve the complete candidate set before
            # tie-breaking so a top-k boundary cannot choose arbitrary equal hits.
            count = sum(len(r["chunks"]) for r in records.values())
            hits = await store.query(query, k=count, filter={"tenant_id": tenant_id,
                                                           "model_version": self.model_version})
            hits = sorted(hits, key=lambda hit: (-hit.score, hit.id))[:top_k]
            results = []
            for hit in hits:
                record = records.get(hit.metadata.get("document_id"))
                if record is None:
                    raise ValueError("UNKNOWN_PDF_VECTOR_DOCUMENT")
                chunk = next((c for c in record["chunks"] if c["chunk_id"] == hit.id), None)
                if chunk is None or hit.metadata != self._metadata(record, chunk):
                    raise ValueError("PDF_VECTOR_METADATA_MISMATCH")
                text = self.evidence.read_chunk(tenant_id, record["document_id"], hit.id)
                if digest(text) != hit.metadata["text_hash"]:
                    raise ValueError("PDF_RETRIEVAL_HASH_MISMATCH")
                results.append({"reference": hit.metadata, "text": text, "score": hit.score,
                                "score_meaning": "cosine_similarity_not_medical_validity",
                                "status": "retrieved_unreviewed",
                                "page_blocks": record["pages"][chunk["page_number"] - 1]["blocks"]})
            return results

    def corpus_snapshot(self, tenant_id: str) -> dict[str, str]:
        """Trusted version inventory for coordinating local retrieval branches."""
        with self._lock(tenant_id):
            states = self._states(tenant_id)
            for state in states.values():
                if state["status"] != "ready":
                    raise ValueError("PDF_INDEX_NOT_READY")
                if state["model"] != self.model or state["model_version"] != self.model_version:
                    raise ValueError("PDF_INDEX_MODEL_MISMATCH")
            return {key: state["record_hash"] for key, state in states.items()}

    async def close(self):
        for store in self._stores.values():
            await store.close()
        self._stores.clear()
