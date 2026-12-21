"""Local PDF retrieval coordination. A failed branch fails the request explicitly."""
import math

from harness.orchestrator.medical_bm25_index import validate_query, verified_hit


class RetrievalFailure(RuntimeError):
    def __init__(self, source, exception_type):
        self.details = {"status": "failed", "source": source, "exception_type": exception_type,
                        "complete_hybrid": False}
        super().__init__(f"RETRIEVAL_FAILED:{source}:{exception_type}")


def reciprocal_rank_fusion(dense, sparse, k=60):
    if type(k) not in (int, float) or not math.isfinite(k) or k <= 0:
        raise ValueError("INVALID_RRF_K")
    combined = {}
    for name, hits in [("dense", dense), ("bm25", sparse)]:
        seen = set()
        rank = 0
        for hit in hits:
            key = hit["reference"]["chunk_id"]
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            row = combined.setdefault(key, {"hit": hit, "dense_rank": None, "bm25_rank": None,
                                             "dense_score": None, "bm25_score": None, "rrf_score": 0.0})
            row[name + "_rank"] = rank
            row[name + "_score"] = hit["score"]
            row["rrf_score"] += 1 / (k + rank)
    return sorted(combined.values(), key=lambda row: (-row["rrf_score"], row["hit"]["reference"]["chunk_id"]))


class MedicalHybridRetrieval:
    def __init__(self, evidence, dense, bm25, *, rrf_k=60, candidate_k=20):
        reciprocal_rank_fusion([], [], rrf_k)
        validate_query("validation", candidate_k)
        self.evidence, self.dense, self.bm25 = evidence, dense, bm25
        self.rrf_k, self.candidate_k = rrf_k, candidate_k

    async def retrieve(self, tenant_id, query, top_k=5, mode="hybrid"):
        validate_query(query, top_k)
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError("INVALID_RETRIEVAL_MODE")
        if top_k > self.candidate_k:
            raise ValueError("TOP_K_EXCEEDS_CANDIDATES")
        snapshots, branches = {}, {"dense": [], "bm25": []}
        names = ["dense", "bm25"] if mode == "hybrid" else [mode]
        for name in names:
            try:
                backend = getattr(self, name)
                snapshots[name] = backend.corpus_snapshot(tenant_id)
                if name == "dense":
                    branches[name] = await backend.retrieve(tenant_id, query, self.candidate_k)
                else:
                    branches[name] = backend.retrieve(tenant_id, query, self.candidate_k)
                for hit in branches[name]:
                    if name == "dense" and (hit["reference"].get("model_version") != backend.model_version or
                                             hit["reference"].get("model") != backend.model):
                        raise ValueError("DENSE_MODEL_VERSION_MISMATCH")
                    verified_hit(self.evidence, tenant_id, hit["reference"], hit["score"])
            except Exception as exc:
                raise RetrievalFailure(name, type(exc).__name__) from exc
        try:
            if mode == "hybrid" and snapshots["dense"] != snapshots["bm25"]:
                raise ValueError("RETRIEVAL_CORPUS_MISMATCH")
            for name in names:
                if getattr(self, name).corpus_snapshot(tenant_id) != snapshots[name]:
                    raise ValueError("RETRIEVAL_CORPUS_CHANGED")
        except Exception as exc:
            raise RetrievalFailure("corpus", type(exc).__name__) from exc
        rows = reciprocal_rank_fusion(branches["dense"], branches["bm25"], self.rrf_k)
        results = []
        for row in rows[:top_k]:
            score = row["rrf_score"] if mode == "hybrid" else row[mode + "_score"]
            try:
                result = verified_hit(self.evidence, tenant_id, row["hit"]["reference"], score)
            except Exception as exc:
                raise RetrievalFailure("evidence", type(exc).__name__) from exc
            result.update({key: value for key, value in row.items() if key != "hit"})
            result["score_meaning"] = "ranking_only_not_medical_validity"
            results.append(result)
        return {"mode": mode, "status": "complete", "complete_hybrid": mode == "hybrid",
                "rrf_k": self.rrf_k, "candidate_k": self.candidate_k,
                "branch_counts": {name: len(branches[name]) for name in names}, "results": results}
