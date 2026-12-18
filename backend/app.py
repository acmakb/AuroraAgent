from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import os

import api as api_module
from database import init_db

BASE_DIR = Path(__file__).resolve().parent.parent  # AuroraAgent/
FRONTEND_DIR = BASE_DIR / "frontend"


def create_app() -> FastAPI:
    app = FastAPI(title="Aurora Agent API") # 创造应用 

    @app.on_event("startup")
    async def _startup_init_db():
        init_db() # FastAPI 启动时自动执行 init_db()。

    app.add_middleware( # 允许跨域
        CORSMiddleware,
        allow_origins=["*"],  # 来源
        allow_credentials=True,  # 凭证
        allow_methods=["*"], # 方法
        allow_headers=["*"], # 头
    )

    # No-cache middleware for development ：开发时避免浏览器缓存前端页面。
    @app.middleware("http")
    async def _no_cache(request, call_next):
        response = await call_next(request)
        path = request.url.path or ""
        if path == "/" or path.endswith((".html", ".js", ".css")):
            # 设置 HTTP 头部，告诉浏览器不要缓存这些资源。
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    app.include_router(api_module.router)#它把 api.py 里面定义的接口挂到当前 app 上。

    # serve frontend static files at root
    # 让 FastAPI 直接托管 frontend 文件夹。如果 FRONTEND_DIR 存在，就把它挂载到根路径 "/"，并且告诉 FastAPI 这是一个静态文件目录，html=True 表示如果访问根路径就返回 index.html。
    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
# 环境变量 HOST，如果没有，就用： 0.0.0.0 
# 优先读取环境变量 PORT，如果没有，就用：
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8000)))


# 用户访问 http://localhost:8000
#         ↓
# FastAPI
#         ↓
# 如果是 /api/... 请求 → 交给 api.py
# 如果是 / 或 html/js/css → 返回 frontend 里的静态文件