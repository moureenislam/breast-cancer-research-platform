import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy.orm import configure_mappers

from app.core.security import hash_password, verify_password
from app.main import app
from app.ml import contract as contract_module
from app.ml import model as model_module
from app.ml.contract import get_contract, readiness
from app.models import entities
from app.schemas.api import RegisterInput


async def asgi_request(path: str, method: str = "GET"):
    sent = []
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "", "headers": [],
             "client": ("test", 1234), "server": ("test", 80), "state": {}}
    await app(scope, receive, send)
    start = next(x for x in sent if x["type"] == "http.response.start")
    body = b"".join(x.get("body", b"") for x in sent if x["type"] == "http.response.body")
    return start["status"], body


class AppContractTests(unittest.TestCase):
    def test_openapi_lists_api_and_admin_paths(self):
        paths = app.openapi()["paths"]
        for path in ("/api/auth/register", "/api/auth/login", "/api/patients", "/api/dashboard/summary", "/api/reports",
                     "/api/admin/users", "/api/admin/audit-logs", "/api/analyses", "/api/studies/{study_id}/image", "/api/references", "/api/references/{reference_id}/image",
                     "/api/patients/{patient_id}/comparison", "/api/predictions/export.csv", "/api/predictions/{prediction_id}/review", "/api/predictions/{prediction_id}/chat"):
            self.assertIn(path, paths)
        self.assertIn("security", paths["/api/admin/users"]["get"])
        self.assertIn("security", paths["/api/analyses"]["post"])

    def test_a_contract_that_is_not_verified_never_runs(self):
        contract = json.loads(json.dumps(get_contract()))
        contract["status"] = "NOT VERIFIED"
        self.assertFalse(readiness(contract)[0])

    def test_active_contract_is_verified_and_all_files_match(self):
        contract = get_contract()
        ready, blockers = readiness(contract)
        self.assertTrue(ready, blockers)
        self.assertEqual(contract["model"]["classes"], ["normal", "benign", "malignant"])
        self.assertIn("test", contract["evaluation"])
        self.assertEqual(contract["inference"]["decision_limit"], 0.7)
        self.assertAlmostEqual(sum(m["weight"] for m in contract["model"]["members"]), 1.0, places=3)

    def test_tampered_checkpoint_hash_fails_closed(self):
        """Changing any one of the five models or the reference library must stop AI analysis."""
        def tampered(change):
            contract = json.loads(json.dumps(get_contract()))
            change(contract)
            return readiness(contract)

        changes = [lambda c, i=i: c["model"]["members"][i]["checkpoint"].update(sha256="0" * 64) for i in range(5)]
        changes += [lambda c, k=k: c["references"].update({k: "0" * 64}) for k in ("index_sha256", "embeddings_sha256")]
        for change in changes:
            ready, blockers = tampered(change)
            self.assertFalse(ready)
            self.assertTrue(any("SHA-256 does not match" in b for b in blockers))
        self.assertFalse(tampered(lambda c: c["model"].update(members=[]))[0])

    def test_missing_contract_makes_inference_return_503(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(model_module, "get_contract",
                                                                    lambda: contract_module.get_contract(Path(folder) / "absent.json")):
            with self.assertRaises(HTTPException) as error:
                model_module.load_model()
        self.assertEqual(error.exception.status_code, 503)

    def test_disabled_flags_fail_closed(self):
        contract = json.loads(json.dumps(get_contract()))
        contract["inference_enabled"] = False
        self.assertFalse(readiness(contract)[0])

    def test_password_strength_and_hashing(self):
        data = RegisterInput(full_name="Researcher", email="user@example.org", password="researcher-passphrase-2026")
        hashed = hash_password(data.password)
        self.assertNotEqual(hashed, data.password)
        self.assertTrue(verify_password(data.password, hashed))
        self.assertFalse(verify_password("incorrect-passphrase", hashed))
        with self.assertRaises(ValueError):
            RegisterInput(full_name="Researcher", email="user@example.org", password="alllettersandnothing")

    def test_tokens_with_wrong_key_bad_algorithm_or_expired_are_rejected(self):
        from datetime import datetime, timedelta, timezone

        import jwt
        from app.core.config import settings
        from app.core.security import decode_token, issue_token

        with patch.object(settings, "secret_key", "unit-test-secret-key-0123456789abcdef"):
            good = issue_token(7, 0)
            self.assertEqual(decode_token(good)["sub"], "7")
            forged = jwt.encode({"sub": "7", "jti": "x", "tv": 0, "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
                                "attacker-key-0123456789abcdef0123456789", algorithm="HS256")
            expired = jwt.encode({"sub": "7", "jti": "x", "tv": 0, "exp": datetime.now(timezone.utc) - timedelta(seconds=1)},
                                 settings.secret_key, algorithm="HS256")
            unsigned = jwt.encode({"sub": "7", "jti": "x", "tv": 0}, None, algorithm="none")
            for token in (forged, expired, unsigned):
                with self.assertRaises(jwt.PyJWTError):
                    decode_token(token)

    def test_short_secret_key_refuses_to_issue_tokens(self):
        from app.core.config import settings
        from app.core.security import issue_token

        with patch.object(settings, "secret_key", "too-short"):
            with self.assertRaises(HTTPException) as error:
                issue_token(1)
        self.assertEqual(error.exception.status_code, 503)

    def test_all_database_mappers_configure(self):
        configure_mappers()
        self.assertIsNotNone(entities.User.__table__.c.token_version)
        self.assertIn("reports", entities.Base.metadata.tables)

    def test_private_patient_api_rejects_missing_token(self):
        status, body = asyncio.run(asgi_request("/api/patients"))
        self.assertEqual(status, 401)
        self.assertIn(b"access token", body)

    def test_analysis_api_rejects_missing_token(self):
        status, _ = asyncio.run(asgi_request("/api/analyses", "POST"))
        self.assertEqual(status, 401)


if __name__ == "__main__":
    unittest.main()
