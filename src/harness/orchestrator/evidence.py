"""Immutable PubMed evidence, scoped by trusted tenant/workflow, not LLM keys.

One bundle per workflow until expiry. Exact retries return the original reference
without refreshing TTL; different content conflicts. After expiry a new save may
create a new ID; old references can never resolve to the replacement.
Caller owns the injected async Redis client. No Settings or network retrieval.
"""
import hashlib
import json
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.exceptions import RedisError


class EvidenceError(Exception):
    """Safe machine-readable error; contains no upstream exception or evidence."""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_bundle_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    workflow_id: str = Field(min_length=1, max_length=128)
    document_count: int = Field(ge=0, le=20)
    pmids: list[str] = Field(max_length=20)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class EvidenceBundle(EvidenceReference):
    tenant_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=4000)
    retrieved_at: str
    source: Literal["pubmed"] = "pubmed"
    documents: list[dict[str, Any]] = Field(max_length=20)
    missing_pmids: list[str] = Field(max_length=20)
    schema_version: Literal[1] = 1

    def reference(self):
        return EvidenceReference(**{k: getattr(self, k) for k in EvidenceReference.model_fields})


def _hash(bundle):
    return hashlib.sha256(canonical(bundle.model_dump(exclude={"content_hash"})).encode()).hexdigest()


def _validate(bundle):
    from datetime import datetime
    try:
        datetime.fromisoformat(bundle.retrieved_at)
        ids = [d["pmid"] for d in bundle.documents]
        if (len(ids) != bundle.document_count or len(set(ids)) != len(ids)
                or len(set(bundle.pmids)) != len(bundle.pmids)
                or len(set(bundle.missing_pmids)) != len(bundle.missing_pmids)
                or set(ids) & set(bundle.missing_pmids)
                or set(ids) | set(bundle.missing_pmids) != set(bundle.pmids)):
            raise ValueError()
        for pmid in bundle.pmids:
            if not isinstance(pmid, str) or not pmid.isascii() or not pmid.isdigit():
                raise ValueError()
        for d in bundle.documents:
            # Validate the B4.1 dictionary without transforming or dropping fields.
            for field in ("pmid", "title", "pubmed_url", "retrieved_at"):
                if not isinstance(d[field], str):
                    raise ValueError()
            for field in ("doi", "abstract", "journal", "publication_date"):
                if d[field] is not None and not isinstance(d[field], str):
                    raise ValueError()
            for field in ("authors", "publication_types"):
                if not isinstance(d[field], list) or not all(isinstance(v, str) for v in d[field]):
                    raise ValueError()
            if d["source"] != "pubmed" or d["pubmed_url"] != f'https://pubmed.ncbi.nlm.nih.gov/{d["pmid"]}/':
                raise ValueError()
    except (KeyError, TypeError, ValueError):
        raise EvidenceError("INVALID_EVIDENCE") from None


class EvidenceStore:
    def __init__(self, redis, *, ttl_seconds=86400, max_bytes=1_000_000):
        if type(ttl_seconds) is not int or ttl_seconds < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Invalid evidence limits")
        self.redis, self.ttl_seconds, self.max_bytes = redis, ttl_seconds, max_bytes

    @staticmethod
    def key(tenant_id, workflow_id):
        if not all(isinstance(v, str) and 1 <= len(v) <= 128 for v in (tenant_id, workflow_id)):
            raise EvidenceError("INVALID_SCOPE")
        scope = hashlib.sha256(canonical([tenant_id, workflow_id]).encode()).hexdigest()
        return "harness:evidence:v1:" + scope

    async def _read(self, tenant_id, workflow_id):
        try:
            raw = await self.redis.get(self.key(tenant_id, workflow_id))
        except RedisError:
            raise EvidenceError("STORAGE_UNAVAILABLE") from None
        if raw is None:
            raise EvidenceError("EVIDENCE_MISSING_OR_EXPIRED")
        if len(raw.encode() if isinstance(raw, str) else raw) > self.max_bytes:
            raise EvidenceError("EVIDENCE_TOO_LARGE")
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError()
            if data.get("schema_version") != 1:
                raise EvidenceError("UNSUPPORTED_VERSION")
            bundle = EvidenceBundle.model_validate(data)
            _validate(bundle)
            if bundle.tenant_id != tenant_id or bundle.workflow_id != workflow_id:
                raise EvidenceError("SCOPE_MISMATCH")
            if _hash(bundle) != bundle.content_hash:
                raise EvidenceError("HASH_MISMATCH")
            return bundle
        except (ValueError, TypeError, UnicodeError):
            raise EvidenceError("CORRUPT_EVIDENCE") from None

    async def save_bundle(self, *, tenant_id, workflow_id, query, retrieved_at, documents, pmids, missing_pmids):
        key = self.key(tenant_id, workflow_id)
        try:
            bundle = EvidenceBundle(evidence_bundle_id=uuid.uuid4().hex, workflow_id=workflow_id,
                tenant_id=tenant_id, query=query, retrieved_at=retrieved_at, documents=documents,
                pmids=pmids, missing_pmids=missing_pmids, document_count=len(documents), content_hash="0" * 64)
            _validate(bundle)
            bundle.content_hash = _hash(bundle)
            raw = canonical(bundle.model_dump()).encode()
        except (ValueError, TypeError):
            raise EvidenceError("INVALID_EVIDENCE") from None
        if len(raw) > self.max_bytes:
            raise EvidenceError("EVIDENCE_TOO_LARGE")
        try:
            saved = await self.redis.set(key, raw, ex=self.ttl_seconds, nx=True)
        except RedisError:
            # EXEC/SET acknowledgement loss is uncertain: never return a reference.
            raise EvidenceError("STORAGE_UNAVAILABLE") from None
        existing = await self._read(tenant_id, workflow_id)
        ignored = {"evidence_bundle_id", "content_hash"}
        if existing.model_dump(exclude=ignored) != bundle.model_dump(exclude=ignored):
            raise EvidenceError("CONTENT_CONFLICT")
        if saved and existing.evidence_bundle_id != bundle.evidence_bundle_id:
            raise EvidenceError("STORAGE_CHANGED")
        reference = existing.reference()
        if len(canonical(reference.model_dump())) > 1800:
            raise EvidenceError("REFERENCE_TOO_LARGE")
        return reference

    async def load_bundle(self, *, tenant_id, workflow_id, reference):
        try:
            ref = EvidenceReference.model_validate(reference)
        except ValidationError:
            raise EvidenceError("INVALID_REFERENCE") from None
        if ref.workflow_id != workflow_id:
            raise EvidenceError("SCOPE_MISMATCH")
        bundle = await self._read(tenant_id, workflow_id)
        if bundle.reference() != ref:
            raise EvidenceError("REFERENCE_MISMATCH")
        return bundle
