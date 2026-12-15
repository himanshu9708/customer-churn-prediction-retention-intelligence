import json
import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import access
from api.routes import predictions
from src.config.settings import APP_NAME

logger = logging.getLogger("uvicorn.error")
metrics = {"requests": 0, "customers_scored": 0, "server_errors": 0, "rate_limited": 0,
           "total_duration_ms": 0.0}


@asynccontextmanager
async def lifespan(app):
    try:
        predictions.get_model()
    except HTTPException:
        logger.warning("Model unavailable at startup. Readiness will retry.")
    yield
    predictions.load_model.cache_clear()


app = FastAPI(title=f"{APP_NAME} API", version="1.1.0", lifespan=lifespan)
app.include_router(predictions.router, prefix="/api/v1", dependencies=[Depends(access.require_key)])


def error_response(request, status, detail, headers=None):
    return JSONResponse(
        {"detail": detail, "request_id": request.state.request_id},
        status_code=status, headers=headers,
    )


@app.exception_handler(StarletteHTTPException)
async def http_error(request, error):
    return error_response(request, error.status_code, error.detail, error.headers)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    # Keep submitted customer values out of error responses.
    issues = [{"field": item["loc"], "message": item["msg"]} for item in error.errors()[:10]]
    return error_response(request, 422, issues)


@app.middleware("http")
async def track_request(request: Request, call_next):
    start = time.perf_counter()
    request.state.request_id = uuid4().hex
    client = request.client.host if request.client else "unknown"
    wait = 0
    if request.url.path.startswith("/api/v1/") or request.url.path == "/metrics":
        wait = access.retry_after(client)

    error_type = None
    try:
        if wait:
            response = error_response(request, 429, "Request limit reached.", {"Retry-After": str(wait)})
        else:
            response = await call_next(request)
    except Exception as error:
        error_type = type(error).__name__
        response = error_response(request, 500, "Unable to process request.")

    duration = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Response-Time-Ms"] = str(duration)
    response.headers["Cache-Control"] = "no-store"
    metrics["requests"] += 1
    metrics["total_duration_ms"] += duration
    metrics["server_errors"] += int(response.status_code >= 500)
    metrics["rate_limited"] += int(response.status_code == 429)
    if response.status_code == 200:
        metrics["customers_scored"] += getattr(request.state, "customers", 0)
    logger.info(json.dumps({
        "request_id": request.state.request_id,
        "route": getattr(request.scope.get("route"), "path", "unmatched"),
        "method": request.method,
        "status": response.status_code,
        "duration_ms": duration,
        "customers": getattr(request.state, "customers", 0),
        "model": getattr(request.state, "model", None),
        "error_type": error_type,
    }))
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if not access.API_KEY:
        raise HTTPException(503, "API key is not configured.")
    predictions.get_model()
    return {"status": "ready"}


@app.get("/metrics", dependencies=[Depends(access.require_key)])
async def request_metrics():
    return {
        **metrics,
        "mean_duration_ms": round(metrics["total_duration_ms"] / max(metrics["requests"], 1), 2),
    }
