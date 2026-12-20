"""Centralized repository path configuration for AuroraAgent."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "documents"
BM25_STATE_PATH = DATA_DIR / "bm25_state.json"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"
MCP_CONFIG_PATH = PROJECT_ROOT / "mcp_servers.json"
