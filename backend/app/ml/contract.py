"""Model contract: the single source of truth for which model may run.

config/model_contract.json is written by ml/export_model.py after training and evaluation.
Inference is allowed only when the contract is VERIFIED, both feature flags are on, and all
checkpoints and the reference library have exactly the SHA-256 recorded in it (fail closed otherwise).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = BACKEND_ROOT / "config" / "model_contract.json"


def get_contract(path: Path | None = None) -> dict:
    path = path or CONTRACT_PATH
    if not path.is_file():
        return {"status": "NOT VERIFIED", "upload_enabled": False, "inference_enabled": False,
                "blockers": [f"Model contract file is missing: {path.name}"]}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def contract_file(relative: str) -> Path:
    return (BACKEND_ROOT / relative).resolve()

@lru_cache(maxsize=16)
def _sha256(path: str, mtime_ns: int, size: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    stat = path.stat()
    return _sha256(str(path), stat.st_mtime_ns, stat.st_size)


def readiness(contract: dict | None = None) -> tuple[bool, list[str]]:
    contract = contract if contract is not None else get_contract()
    blockers = list(contract.get("blockers", []))
    model = contract.get("model", {})
    members = model.get("members") or []
    references = contract.get("references", {})
    required = {
        "status": contract.get("status") == "VERIFIED",
        "model members": bool(members),
        "model license": bool(model.get("license")) and model.get("license") != "NOT VERIFIED",
        "reference library": bool(references.get("path")),
    }
    files: list[tuple[str, str | None]] = []
    for member in members:
        name, checkpoint = member.get("architecture", "?"), member.get("checkpoint", {})
        required[f"checkpoint identity ({name})"] = bool(checkpoint.get("path")) and checkpoint.get("status") == "VERIFIED"
        required[f"checkpoint SHA-256 ({name})"] = bool(checkpoint.get("sha256"))
        required[f"XAI target layer ({name})"] = bool(member.get("target_layer"))
        if checkpoint.get("path"):
            files.append((checkpoint["path"], checkpoint.get("sha256")))
    if references.get("path"):
        for file, key in (("index.json", "index_sha256"), ("embeddings.npy", "embeddings_sha256")):
            required[f"reference library SHA-256 ({file})"] = bool(references.get(key))
            files.append((f"{references['path']}/{file}", references.get(key)))
    for requirement, satisfied in required.items():
        if not satisfied:
            blockers.append(f"Verified model contract requirement missing: {requirement}")
    for relative, expected in files:
        path = contract_file(relative)
        if not path.is_file():
            blockers.append(f"Model file not found: {relative}")
        elif expected and file_sha256(path) != expected.lower():
            blockers.append(f"SHA-256 does not match the contract for {relative}; the file may be corrupted or replaced")
    if not (contract.get("upload_enabled") and contract.get("inference_enabled")):
        blockers.append("Upload or inference is disabled in the model contract")
    return not blockers, blockers