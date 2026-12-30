
"""Isolated authenticated API fixtures for regression testing."""

import secrets
import pytest
from fastapi.testclient import TestClient

from backend import auth, main, report_generator


@pytest.fixture
def isolated_api(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    reports_dir = tmp_path / "reports"

    sessions_dir.mkdir()
    reports_dir.mkdir()

    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "users.db")
    monkeypatch.setattr(auth, "SECRET_KEY", secrets.token_hex(32))

    monkeypatch.setattr(main, "SESSIONS", {})
    monkeypatch.setattr(main, "TEMP_SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(main, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(report_generator, "REPORTS_DIR", reports_dir)

    auth.init_db()
    main._init_report_ownership()

    return sessions_dir, reports_dir


@pytest.fixture
def client(isolated_api, monkeypatch, request):
    sessions_dir, reports_dir = isolated_api

    if hasattr(request.module, "TEMP_SESSIONS_DIR"):
        monkeypatch.setattr(
            request.module, "TEMP_SESSIONS_DIR", sessions_dir
        )

    if hasattr(request.module, "REPORTS_DIR"):
        monkeypatch.setattr(
            request.module, "REPORTS_DIR", reports_dir
        )

    with TestClient(main.app) as test_client:
        password = secrets.token_urlsafe(24)
        email = "regression@example.com"

        registration = test_client.post(
            "/api/auth/register",
            json={
                "name": "Regression Test User",
                "email": email,
                "password": password,
            },
        )

        assert registration.status_code == 201

        login = test_client.post(
            "/api/auth/login",
            json={
                "email": email,
                "password": password,
            },
        )

        assert login.status_code == 200

        assert test_client.get(
            "/api/auth/me"
        ).status_code == 200

        yield test_client
