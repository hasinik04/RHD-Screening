"""Permanent authentication and password recovery tests."""

import secrets
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import auth


@pytest.fixture
def security_api(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "auth_test.db")
    monkeypatch.setattr(auth, "SECRET_KEY", secrets.token_hex(32))

    emails = []

    def fake_email(email, token):
        emails.append((email, token))

    monkeypatch.setattr(auth, "send_reset_email", fake_email)

    auth.init_db()

    app = FastAPI()
    app.include_router(auth.router)

    with TestClient(app) as client:
        yield client, emails


def register_user(client):
    email = "security@example.com"
    password = secrets.token_urlsafe(24)

    response = client.post(
        "/api/auth/register",
        json={
            "name": "Security Test User",
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 201
    return email, password


def login_user(client, email, password):
    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )

    assert response.status_code == 200
    return response.json()["access_token"]


def request_reset(client, email):
    return client.post(
        "/api/auth/forgot-password",
        json={"email": email},
    )


def reset_password(client, token, password):
    return client.post(
        "/api/auth/reset-password",
        json={"token": token, "password": password},
    )


def test_registration(security_api):
    client, emails = security_api
    register_user(client)


def test_duplicate_registration(security_api):
    client, emails = security_api
    email, password = register_user(client)

    response = client.post(
        "/api/auth/register",
        json={
            "name": "Duplicate User",
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 409


def test_valid_login(security_api):
    client, emails = security_api
    email, password = register_user(client)
    token = login_user(client, email, password)

    assert token
    assert client.get("/api/auth/me").status_code == 200


def test_invalid_login(security_api):
    client, emails = security_api
    email, password = register_user(client)

    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": "WrongPassword123"},
    )

    assert response.status_code == 401


def test_unauthorized_profile(security_api):
    client, emails = security_api
    assert client.get("/api/auth/me").status_code == 401


def test_logout_revokes_token(security_api):
    client, emails = security_api
    email, password = register_user(client)
    token = login_user(client, email, password)

    headers = {"Authorization": f"Bearer {token}"}

    assert client.post(
        "/api/auth/logout", headers=headers
    ).status_code == 200

    assert client.get(
        "/api/auth/me", headers=headers
    ).status_code == 401


def test_forgot_password_privacy(security_api):
    client, emails = security_api
    email, password = register_user(client)

    known = request_reset(client, email)
    unknown = request_reset(client, "unknown@example.com")

    assert known.status_code == 200
    assert unknown.status_code == 200
    assert known.json() == unknown.json()
    assert len(emails) == 1
    assert emails[0][0] == email
    assert emails[0][1] not in known.text


def test_invalid_reset_token(security_api):
    client, emails = security_api
    password = secrets.token_urlsafe(24)

    response = reset_password(
        client, secrets.token_urlsafe(32), password
    )

    assert response.status_code == 400


def test_reset_token_single_use(security_api):
    client, emails = security_api
    email, password = register_user(client)

    assert request_reset(client, email).status_code == 200
    assert len(emails) == 1

    token = emails[0][1]
    new_password = secrets.token_urlsafe(24)

    assert reset_password(
        client, token, new_password
    ).status_code == 200

    assert reset_password(
        client, token, new_password
    ).status_code == 400


def test_reset_invalidates_old_sessions(security_api):
    client, emails = security_api
    email, password = register_user(client)
    old_token = login_user(client, email, password)

    assert request_reset(client, email).status_code == 200

    new_password = secrets.token_urlsafe(24)

    assert reset_password(
        client, emails[0][1], new_password
    ).status_code == 200

    headers = {"Authorization": f"Bearer {old_token}"}

    assert client.get(
        "/api/auth/me", headers=headers
    ).status_code == 401

    assert client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    ).status_code == 401

    assert login_user(client, email, new_password)


def test_reset_token_expiration(security_api):
    client, emails = security_api
    email, password = register_user(client)

    assert request_reset(client, email).status_code == 200
    assert len(emails) == 1

    with auth.get_db() as db:
        db.execute(
            "UPDATE password_reset_tokens SET expires_at = 0"
        )
        db.commit()

    response = reset_password(
        client,
        emails[0][1],
        secrets.token_urlsafe(24),
    )

    assert response.status_code == 400


def test_reset_token_stored_as_hash(security_api):
    client, emails = security_api
    email, password = register_user(client)

    assert request_reset(client, email).status_code == 200

    token = emails[0][1]

    with auth.get_db() as db:
        row = db.execute(
            "SELECT token_hash FROM password_reset_tokens"
        ).fetchone()

    assert row is not None
    assert row["token_hash"] != token
    assert row["token_hash"] == auth.reset_hash(token)
    assert len(row["token_hash"]) == 64


def test_reset_email_rate_limit(security_api):
    client, emails = security_api
    email, password = register_user(client)

    responses = [
        request_reset(client, email)
        for _ in range(5)
    ]

    assert all(r.status_code == 200 for r in responses)
    assert all(r.json() == responses[0].json() for r in responses)
    assert len(emails) == 3


def test_reset_invalidates_other_reset_tokens(security_api):
    client, emails = security_api
    email, password = register_user(client)

    assert request_reset(client, email).status_code == 200
    assert request_reset(client, email).status_code == 200
    assert len(emails) == 2

    new_password = secrets.token_urlsafe(24)

    assert reset_password(
        client, emails[0][1], new_password
    ).status_code == 200

    assert reset_password(
        client, emails[1][1], new_password
    ).status_code == 400


def test_short_reset_password_rejected(security_api):
    client, emails = security_api
    email, password = register_user(client)

    assert request_reset(client, email).status_code == 200

    assert reset_password(
        client, emails[0][1], "abc"
    ).status_code == 422

    assert reset_password(
        client, emails[0][1], secrets.token_urlsafe(24)
    ).status_code == 200


def test_logout_preserves_separate_session(security_api):
    client, emails = security_api
    email, password = register_user(client)

    token_one = login_user(client, email, password)
    token_two = login_user(client, email, password)

    assert token_one != token_two

    client.cookies.clear()

    headers_one = {
        "Authorization": f"Bearer {token_one}"
    }

    headers_two = {
        "Authorization": f"Bearer {token_two}"
    }

    assert client.post(
        "/api/auth/logout", headers=headers_one
    ).status_code == 200

    assert client.get(
        "/api/auth/me", headers=headers_one
    ).status_code == 401

    assert client.get(
        "/api/auth/me", headers=headers_two
    ).status_code == 200


def test_csrf_untrusted_origin(client):
    response = client.post(
        "/api/auth/logout",
        headers={"Origin": "https://untrusted.example.com"},
    )

    assert response.status_code == 403
    assert client.get("/api/auth/me").status_code == 200


def test_csrf_cross_site_request(client):
    response = client.post(
        "/api/auth/logout",
        headers={"Sec-Fetch-Site": "cross-site"},
    )

    assert response.status_code == 403
    assert client.get("/api/auth/me").status_code == 200


def test_csrf_trusted_origin(client):
    origin = "http" + "://localhost:5173"

    response = client.post(
        "/api/auth/logout",
        headers={
            "Origin": origin,
            "Sec-Fetch-Site": "same-origin",
        },
    )

    assert response.status_code == 200
    assert client.get("/api/auth/me").status_code == 401


def test_csrf_missing_origin(client):
    response = client.post(
        "/api/auth/logout",
        headers={"Sec-Fetch-Site": "same-origin"},
    )

    assert response.status_code == 403
    assert client.get("/api/auth/me").status_code == 200


def test_sensitive_response_no_cache(client):
    response = client.get("/api/auth/me")

    assert response.status_code == 200
    assert "no-store" in response.headers.get("cache-control", "")
    assert response.headers.get("pragma") == "no-cache"


def test_api_content_type_protection(client):
    response = client.get("/api/auth/me")

    assert response.headers.get(
        "x-content-type-options"
    ) == "nosniff"
