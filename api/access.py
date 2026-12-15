"""Shared API key and per-client rate limit for a single worker."""
import os
import secrets
import time

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from src.config.settings import API_KEY

LIMIT = int(os.getenv("API_REQUESTS_PER_MINUTE", "60"))
if LIMIT < 1:
    raise ValueError("API_REQUESTS_PER_MINUTE must be positive")

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
counts = {}
window = 0


def require_key(key: str | None = Security(key_header)):
    if not API_KEY:
        raise HTTPException(503, "API key is not configured.")
    if not key or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(401, "Invalid or missing API key.")


def retry_after(client):
    global window
    now = int(time.monotonic())
    minute = now // 60
    if minute != window:
        counts.clear()
        window = minute
    counts[client] = counts.get(client, 0) + 1
    if counts[client] > LIMIT:
        return 60 - now % 60
    return 0
