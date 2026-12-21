"""Small offline PDF BM25 index. No stemming, synonyms or acronym expansion.

Persist a versioned corpus snapshot; rebuild term statistics deterministically
from verified source chunks on each query. Never merge tenant statistics.
"""
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import tempfile

from harness.orchestrator.pdf_evidence import PDFEvidenceStore, canonical, digest

VERSION = "pdf-bm25-okapi-v1-ascii-alnum"


def tokenize(text: str) -> list[str]:
    """Exact alphanumeric tokens: HbA1c -> hba1c, TNF-alpha -> tnf, alpha."""
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(documents: list[list[str]], query: list[str], k1=1.5, b=0.75) -> list[float]:
    """Okapi BM25 with positive Robertson IDF; unique query terms counted once."""
    if not math.isfinite(k1) or not math.isfinite(b) or k1 <= 0 or not 0 <= b <= 1:
        raise ValueError("INVALID_BM25_PARAMETERS")
    n = len(documents)
    average = sum(map(len, documents)) / n if n else 0
    if not average:
        return [0.0] * n
    counts = [Counter(doc) for doc in documents]
    df = Counter(term for doc in counts for term in doc)
    scores = []
    for terms, counts_i in zip(documents, counts):
        score = 0.0
        for term in sorted(set(query)):
            tf = counts_i[term]
            if tf:
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(terms) / average))
        scores.append(score)
    return scores


def validate_query(query, top_k):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("EMPTY_QUERY")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("INVALID_TOP_K")


def reference(record, chunk):
    return {"tenant_id": record["tenant_id"], "document_id": record["document_id"],
            "file_sha256": record["file_sha256"], "record_hash": record["record_hash"],
            "parser_version": record["parser_version"], "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"], "start_char": chunk["start_char"],
            "end_char": chunk["end_char"], "text_hash": chunk["text_hash"]}


def verified_hit(evidence, tenant_id, ref, score):
    if ref["tenant_id"] != tenant_id:
        raise ValueError("PDF_RETRIEVAL_TENANT_MISMATCH")
    record = evidence.load(tenant_id, ref["document_id"])
    chunk = next((c for c in record["chunks"] if c["chunk_id"] == ref["chunk_id"]), None)
    if chunk is None or any(ref.get(key) != value for key, value in reference(record, chunk).items()):
        raise ValueError("PDF_RETRIEVAL_SOURCE_MISMATCH")
    text = evidence.read_chunk(tenant_id, ref["document_id"], ref["chunk_id"])
    if digest(text) != ref["text_hash"]:
        raise ValueError("PDF_RETRIEVAL_HASH_MISMATCH")
    return {"reference": ref, "text": text, "score": score,
            "status": "retrieved_unreviewed",
            "page_blocks": record["pages"][chunk["page_number"] - 1]["blocks"]}


class MedicalBM25Index:
    def __init__(self, evidence: PDFEvidenceStore, root: str | Path):
        self.evidence = evidence
        self.root = Path(root)

    def _path(self, tenant_id):
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("TRUSTED_TENANT_REQUIRED")
        return self.root / digest(tenant_id) / "corpus.json"

    def build(self, tenant_id: str, document_ids: list[str]) -> dict:
        """Atomically replace the entire tenant corpus, not append.

        For a changed PDF, callers supply the new content ID and omit the old
        ID. No filename-based identity is inferred. A failed build leaves the
        previous snapshot intact; queries revalidate every source version.
        """
        path = self._path(tenant_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_suffix(".lock")
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        temp = None
        try:
            documents = {}
            for document_id in sorted(set(document_ids)):
                record = self.evidence.load(tenant_id, document_id)
                if record["status"] != "complete" or not record["chunks"]:
                    raise ValueError("PDF_NOT_COMPLETELY_PARSED")
                documents[document_id] = record["record_hash"]
            body = {"version": VERSION, "tenant_id": tenant_id, "documents": documents}
            body["snapshot_hash"] = digest(canonical(body))
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) == body:
                return body
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                json.dump(body, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
            return body
        finally:
            if temp is not None and temp.exists():
                temp.unlink()
            lock.unlink()

    def corpus_snapshot(self, tenant_id: str) -> dict[str, str]:
        path = self._path(tenant_id)
        if not path.exists():
            return {}
        body = json.loads(path.read_text(encoding="utf-8"))
        saved_hash = body.pop("snapshot_hash")
        if body["tenant_id"] != tenant_id or body["version"] != VERSION or digest(canonical(body)) != saved_hash:
            raise ValueError("BM25_SNAPSHOT_INVALID")
        for doc, expected in body["documents"].items():
            if self.evidence.load(tenant_id, doc)["record_hash"] != expected:
                raise ValueError("BM25_SOURCE_VERSION_CHANGED")
        return body["documents"]

    def retrieve(self, tenant_id: str, query: str, top_k: int = 5) -> list[dict]:
        validate_query(query, top_k)
        snapshot = self.corpus_snapshot(tenant_id)
        candidates = []
        for document_id, expected in sorted(snapshot.items()):
            record = self.evidence.load(tenant_id, document_id)
            if record["record_hash"] != expected:
                raise ValueError("BM25_SOURCE_VERSION_CHANGED")
            candidates.extend((reference(record, c), tokenize(c["text"])) for c in record["chunks"])
        scores = bm25_scores([tokens for _, tokens in candidates], tokenize(query))
        ranked = sorted(((ref, score) for (ref, _), score in zip(candidates, scores) if score > 0),
                        key=lambda item: (-item[1], item[0]["chunk_id"]))[:top_k]
        hits = [verified_hit(self.evidence, tenant_id, ref, score) for ref, score in ranked]
        for hit in hits:
            hit["score_meaning"] = "bm25_relevance_not_medical_validity"
        if self.corpus_snapshot(tenant_id) != snapshot:
            raise ValueError("BM25_CORPUS_CHANGED_DURING_QUERY")
        return hits
