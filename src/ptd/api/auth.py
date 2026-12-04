"""Password hashing (PBKDF2, standard library) and JWT login with roles."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time

import jwt

SECRET = os.environ.get("PTD_JWT_SECRET") or secrets.token_hex(32)
ROLES = ("admin", "inspector", "consumer")


def hash_password(pw: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(8)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 200_000).hex()
    return f"{salt}${dk}"


def check_password(pw: str, stored: str) -> bool:
    salt, _ = stored.split("$", 1)
    return hmac.compare_digest(hash_password(pw, salt), stored)


def make_token(username: str, role: str, ttl: int = 12 * 3600) -> str:
    return jwt.encode({"sub": username, "role": role, "exp": int(time.time()) + ttl}, SECRET, algorithm="HS256")


def read_token(token: str) -> dict:
    return jwt.decode(token, SECRET, algorithms=["HS256"])
