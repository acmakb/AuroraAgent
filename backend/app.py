"""FastAPI application entrypoint with hardened CORS, lifespan init, and security headers."""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

import api as api_module  # noqa: E402
from database import init_db  # noqa: E402
from security import resolve_cors_config  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent  # AuroraAgent/
FRONTEND_DIR = BASE_DIR / "frontend"

# Pragmatic CSP for Vue 3 CDN runtime template compiler without allowing unsafe inline <script>.
APP_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-eval' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://unpkg.com; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com; "
    "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com data:; "
    "img-src 'self' https: data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    yield
    api_module.ingestion_service.shutdown(wait=False)


def create_app(
    *,
    cors_origins_raw: str | None = None,
    cors_allow_credentials_raw: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Aurora Agent API",
        version="0.1.0",
        lifespan=_lifespan,
    )

    allow_origins, allow_credentials = resolve_cors_config(
        cors_origins_raw if cors_origins_raw is not None else os.getenv("CORS_ALLOW_ORIGINS"),
        (
            cors_allow_credentials_raw
            if cors_allow_credentials_raw is not None
            else os.getenv("CORS_ALLOW_CREDENTIALS")
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def _security_and_cache_headers(request, call_next):
        response = await call_next(request)
        path = request.url.path or ""

        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")

        # Keep FastAPI's built-in Swagger/ReDoc UI working while enforcing strict CSP on app pages.
        if not path.startswith(("/docs", "/redoc", "/openapi.json")):
            response.headers.setdefault("Content-Security-Policy", APP_CONTENT_SECURITY_POLICY)

        if path == "/" or path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"

        return response

    app.include_router(api_module.router)

    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8000)))
