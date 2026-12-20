"""FastAPI application entrypoint with hardened CORS, lifespan init, and security headers."""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

import api as api_module  # noqa: E402
from database import init_db  # noqa: E402
from security import resolve_cors_config  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent  # AuroraAgent/
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"

# Strict CSP enabled by Vite pre-compiled Vue 3 SFC bundles (zero unsafe-eval, zero unsafe-inline scripts, zero external JS CDNs).
APP_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "font-src 'self' data:; "
    "img-src 'self' https: data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    api_module.ingestion_service.recover_stale_jobs()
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
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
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

        if path.startswith("/assets/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif path == "/" or path.endswith(".html"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"

        return response

    app.include_router(api_module.router)

    if FRONTEND_DIST_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="static")
    else:
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        async def _frontend_build_hint():
            return HTMLResponse(
                "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
                "<title>AuroraAgent</title><body style='font-family:system-ui;padding:40px'>"
                "<h2>AuroraAgent 前端尚未构建</h2>"
                "<p>请在项目根目录执行以下命令编译前端静态资源后刷新页面：</p>"
                "<pre>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</pre>"
                "<p>或使用开发热重载模式：<code>cd frontend &amp;&amp; npm run dev</code></p>"
                "</body></html>"
            )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8000)))
