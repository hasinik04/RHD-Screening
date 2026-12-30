
import os
import re
import sqlite3
import secrets
from pathlib import Path
from datetime import datetime, timedelta, timezone
from contextlib import closing

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import APIRouter, HTTPException, Depends, Request, Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

DATA_DIR = Path(__file__).resolve().parent / "auth_data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "users.db"

SECRET_FILE = DATA_DIR / "jwt_secret.key"

SECRET_KEY = os.environ.get("RHD_JWT_SECRET")

if not SECRET_KEY:
    SECRET_KEY = SECRET_FILE.read_text(encoding="utf-8").strip()

if len(SECRET_KEY) < 32:
    raise RuntimeError("JWT secret must contain at least 32 characters")
ALGORITHM = "HS256"

hasher = PasswordHasher()
security = HTTPBearer(auto_error=False)

DUMMY_HASH = hasher.hash(secrets.token_hex(32))


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(get_db()) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS revoked_tokens (
                jti TEXT PRIMARY KEY,
                expires_at INTEGER NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expiry
            ON revoked_tokens (expires_at)
        """)
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users)")
        }

        if "session_version" not in columns:
            conn.execute("""
                ALTER TABLE users
                ADD COLUMN session_version INTEGER NOT NULL DEFAULT 0
            """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                used_at INTEGER,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_reset_user
            ON password_reset_tokens(user_id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS password_reset_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email_key TEXT NOT NULL,
                ip_key TEXT NOT NULL,
                requested_at INTEGER NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_reset_request_time
            ON password_reset_requests(requested_at)
        """)

        conn.commit()

init_db()


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


def create_token(user_id, session_version=0):
    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(hours=2),
        "jti": secrets.token_hex(32),
        "sv": session_version
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )


@router.post("/register", status_code=201)
def register(data: RegisterRequest):
    email = data.email.strip().lower()
    name = data.name.strip()

    if not name:
        raise HTTPException(400, "Enter your name")

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(400, "Invalid email address")

    password_hash = hasher.hash(data.password)

    try:
        with closing(get_db()) as conn:
            conn.execute(
                """
                INSERT INTO users
                (name, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (name, email, password_hash)
            )
            conn.commit()

    except sqlite3.IntegrityError:
        raise HTTPException(
            409, "Unable to register this email"
        )

    return {
        "message": "Account created successfully"
    }


@router.post("/login")
def login(data: LoginRequest, response: Response):
    email = data.email.strip().lower()

    with closing(get_db()) as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

    stored_hash = user["password_hash"] if user else DUMMY_HASH

    try:
        valid = hasher.verify(stored_hash, data.password)
    except VerificationError:
        valid = False

    if not user or not valid:
        raise HTTPException(
            401, "Invalid email or password"
        )

    token = create_token(user["id"], user["session_version"])

    response.set_cookie(
        key="rhd_session",
        value=token,
        httponly=True,
        secure=os.environ.get("RHD_COOKIE_SECURE", "false").lower() == "true",
        samesite="strict",
        max_age=7200,
        path="/api"
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "name": user["name"],
            "email": user["email"]
        }
    }


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    token = (
        credentials.credentials
        if credentials is not None
        else request.cookies.get("rhd_session")
    )

    if not token:
        raise HTTPException(401, "Authentication required")

    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp", "iat", "jti"]}
        )
        user_id = int(payload["sub"])

    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise HTTPException(
            401, "Invalid or expired session"
        )

    with closing(get_db()) as conn:
        revoked = conn.execute(
            "SELECT 1 FROM revoked_tokens WHERE jti = ?",
            (payload["jti"],)
        ).fetchone()

        if revoked is not None:
            raise HTTPException(401, "Session has been revoked")

        user = conn.execute(
            "SELECT id, name, email, session_version FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()

    if not user:
        raise HTTPException(401, "User not found")

    if payload.get("sv", 0) != user["session_version"]:
        raise HTTPException(401, "Session is no longer valid")

    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"]
    }


@router.get("/me")
def profile(user=Depends(get_current_user)):
    return user




@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    tokens = set()

    cookie_token = request.cookies.get("rhd_session")
    if cookie_token:
        tokens.add(cookie_token)

    if credentials is not None:
        tokens.add(credentials.credentials)

    now = int(datetime.now(timezone.utc).timestamp())

    with closing(get_db()) as conn:
        conn.execute(
            "DELETE FROM revoked_tokens WHERE expires_at <= ?",
            (now,)
        )

        for token in tokens:
            try:
                payload = jwt.decode(
                    token,
                    SECRET_KEY,
                    algorithms=[ALGORITHM],
                    options={
                        "require": ["sub", "exp", "iat", "jti"]
                    }
                )

                conn.execute(
                    """
                    INSERT OR IGNORE INTO revoked_tokens
                    (jti, expires_at)
                    VALUES (?, ?)
                    """,
                    (payload["jti"], int(payload["exp"]))
                )

            except (jwt.InvalidTokenError, ValueError, TypeError):
                continue

        conn.commit()

    response.delete_cookie(
        key="rhd_session",
        path="/api",
        httponly=True,
        secure=os.environ.get("RHD_COOKIE_SECURE", "false").lower() == "true",
        samesite="strict"
    )

    return {"message": "Logged out successfully"}



# Secure password reset functionality

import hashlib
import smtplib
import ssl
import logging
import time
from email.message import EmailMessage
from fastapi import BackgroundTasks
from urllib.parse import urlsplit

RESET_EXPIRY = 600
RESET_WINDOW = 900
RESET_MESSAGE = (
    "If an account exists for this email, "
    "a password reset link will be sent."
)

class ForgotPasswordRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)

class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=32, max_length=128)
    password: str = Field(min_length=8, max_length=128)


def reset_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def send_reset_email(email, token):
    sender = os.environ.get("RHD_SMTP_EMAIL")
    password = os.environ.get("RHD_SMTP_PASSWORD")
    base_url = os.environ.get(
        "RHD_RESET_BASE_URL", "http://localhost:5173"
    ).rstrip("/")

    if not sender or not password:
        raise RuntimeError("SMTP is not configured")

    parsed = urlsplit(base_url)

    if not (
        parsed.scheme == "https"
        or (
            parsed.scheme == "http"
            and parsed.hostname in ("localhost", "127.0.0.1")
        )
    ) or parsed.query or parsed.fragment or parsed.username or not parsed.hostname:
        raise RuntimeError("Invalid reset base URL")

    reset_link = f"{base_url}/#reset={token}"

    message = EmailMessage()
    message["Subject"] = "RHD Screening - Password Reset"
    message["From"] = sender
    message["To"] = email

    message.set_content(
        "Hello,\n\n"
        "A password reset was requested for your "
        "RHD Screening account.\n\n"
        f"Reset your password: {reset_link}\n\n"
        "This link expires in 10 minutes and can "
        "only be used once.\n\n"
        "If you did not request this reset, "
        "please ignore this email.\n\n"
        "Regards,\nRHD Screening Team"
    )

    with smtplib.SMTP(
        os.environ.get("RHD_SMTP_HOST", "smtp.gmail.com"),
        int(os.environ.get("RHD_SMTP_PORT", "587")),
        timeout=30
    ) as server:
        server.ehlo()
        server.starttls(context=ssl.create_default_context())
        server.ehlo()
        server.login(sender, password)
        server.send_message(message)


def deliver_reset_email(email, token):
    try:
        send_reset_email(email, token)
    except Exception:
        logging.getLogger(__name__).warning(
            "Password reset email delivery failed"
        )
        with closing(get_db()) as conn:
            conn.execute(
                "DELETE FROM password_reset_tokens WHERE token_hash = ?",
                (reset_hash(token),)
            )
            conn.commit()


@router.post("/forgot-password")
def forgot_password(
    data: ForgotPasswordRequest,
    request: Request,
    background_tasks: BackgroundTasks
):
    email = data.email.strip().lower()
    now = int(time.time())

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return {"message": RESET_MESSAGE}

    email_key = reset_hash(email)
    ip_key = reset_hash(
        request.client.host if request.client else "unknown"
    )

    with closing(get_db()) as conn:
        conn.execute("BEGIN IMMEDIATE")

        conn.execute(
            "DELETE FROM password_reset_requests WHERE requested_at <= ?",
            (now - RESET_WINDOW,)
        )

        conn.execute(
            "DELETE FROM password_reset_tokens WHERE expires_at <= ?",
            (now,)
        )

        email_count = conn.execute(
            "SELECT COUNT(*) FROM password_reset_requests WHERE email_key = ?",
            (email_key,)
        ).fetchone()[0]

        ip_count = conn.execute(
            "SELECT COUNT(*) FROM password_reset_requests WHERE ip_key = ?",
            (ip_key,)
        ).fetchone()[0]

        if email_count >= 3 or ip_count >= 10:
            conn.commit()
            return {"message": RESET_MESSAGE}

        conn.execute(
            """
            INSERT INTO password_reset_requests
            (email_key, ip_key, requested_at)
            VALUES (?, ?, ?)
            """,
            (email_key, ip_key, now)
        )

        user = conn.execute(
            "SELECT id, email FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        if not user:
            conn.commit()
            return {"message": RESET_MESSAGE}

        token = secrets.token_urlsafe(32)

        conn.execute(
            """
            INSERT INTO password_reset_tokens
            (token_hash, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                reset_hash(token),
                user["id"],
                now,
                now + RESET_EXPIRY
            )
        )

        conn.commit()

    background_tasks.add_task(
        deliver_reset_email, email, token
    )

    return {"message": RESET_MESSAGE}


@router.post("/reset-password")
def reset_password(data: ResetPasswordRequest):
    token_hash = reset_hash(data.token)

    with closing(get_db()) as conn:
        token_row = conn.execute(
            """
            SELECT user_id FROM password_reset_tokens
            WHERE token_hash = ?
            AND used_at IS NULL
            AND expires_at > ?
            """,
            (token_hash, int(time.time()))
        ).fetchone()

    if not token_row:
        raise HTTPException(400, "Invalid or expired reset link")

    new_hash = hasher.hash(data.password)

    with closing(get_db()) as conn:
        conn.execute("BEGIN IMMEDIATE")

        now = int(time.time())

        token_row = conn.execute(
            """
            SELECT user_id FROM password_reset_tokens
            WHERE token_hash = ?
            AND used_at IS NULL
            AND expires_at > ?
            """,
            (token_hash, now)
        ).fetchone()

        if not token_row:
            raise HTTPException(400, "Invalid or expired reset link")

        user_id = token_row["user_id"]

        result = conn.execute(
            """
            UPDATE users
            SET password_hash = ?,
                session_version = session_version + 1
            WHERE id = ?
            """,
            (new_hash, user_id)
        )

        if result.rowcount != 1:
            raise HTTPException(400, "Invalid or expired reset link")

        conn.execute(
            """
            UPDATE password_reset_tokens
            SET used_at = ?
            WHERE user_id = ? AND used_at IS NULL
            """,
            (now, user_id)
        )

        conn.commit()

    return {
        "message": "Password updated successfully. Please log in again."
    }
