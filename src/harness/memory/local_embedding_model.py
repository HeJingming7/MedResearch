"""Pinned local FastEmbed assets. Verification never accesses the network."""
import hashlib
import json
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"
REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "model_optimized.onnx")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_hash(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_model(directory, model=MODEL):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["model"] != model or set(manifest["files"]) != set(FILES):
        raise ValueError("LOCAL_MODEL_IDENTITY_MISMATCH")
    for name in FILES:
        if file_hash(root / name) != manifest["files"][name]["sha256"]:
            raise ValueError("LOCAL_MODEL_HASH_MISMATCH")
    if manifest_hash(manifest["files"]) != manifest["content_hash"]:
        raise ValueError("LOCAL_MODEL_MANIFEST_MISMATCH")
    return manifest
