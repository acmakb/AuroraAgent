"""Dynamic Model Context Protocol (MCP 2.4+) Client Gateway for AuroraAgent.

Loads external & built-in MCP server definitions from `mcp_servers.json` (or MCP_SERVERS_CONFIG),
dynamically discovers tools/resources over real MCP stdio JSON-RPC sessions, caches discovered
schemas, and executes tool calls cleanly with timeout & graceful error isolation.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MCP_CONFIG_PATH = ROOT_DIR / "mcp_servers.json"

MCP_ENABLED = os.getenv("MCP_ENABLED", "true").strip().lower() != "false"


@dataclass
class MCPServerSpec:
    name: str
    description: str = ""
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    timeout_seconds: float = 35.0


@dataclass
class MCPDiscoveredTool:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]


class MCPClientGateway:
    """Config-driven MCP 2.4+ client gateway supporting dynamic discovery & JSON-RPC tool execution."""

    def __init__(self, config_path: Path | str | None = None):
        raw_path = config_path or os.getenv("MCP_SERVERS_CONFIG") or DEFAULT_MCP_CONFIG_PATH
        self.config_path = Path(raw_path)
        self._lock = threading.RLock()
        self._servers: dict[str, MCPServerSpec] = {}
        self._tools_cache: dict[str, list[MCPDiscoveredTool]] = {}
        self._resources_cache: dict[str, list[dict[str, Any]]] = {}
        self._status_cache: dict[str, dict[str, Any]] = {}
        self._load_config()

    def _resolve_placeholders(self, value: str) -> str:
        return (
            value.replace("${PYTHON_EXECUTABLE}", sys.executable)
            .replace("${ROOT_DIR}", str(ROOT_DIR))
        )

    def _load_config(self) -> None:
        with self._lock:
            self._servers.clear()
            if not self.config_path.is_file():
                # Default built-in Aurora MCP server if config file missing
                self._servers["aurora-tools"] = MCPServerSpec(
                    name="aurora-tools",
                    description="AuroraAgent built-in MCP 2.4 tool server",
                    transport="stdio",
                    command=sys.executable,
                    args=[str(ROOT_DIR / "backend" / "mcp_tools_server.py")],
                    enabled=True,
                )
                return

            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to load MCP config %s: %s", self.config_path, exc)
                return

            for entry in raw.get("servers") or []:
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                cmd = self._resolve_placeholders(str(entry.get("command") or ""))
                args = [self._resolve_placeholders(str(a)) for a in (entry.get("args") or [])]
                # Resolve relative script path against ROOT_DIR when present
                resolved_args = []
                for arg in args:
                    candidate = ROOT_DIR / arg
                    if not Path(arg).is_absolute() and candidate.exists():
                        resolved_args.append(str(candidate))
                    else:
                        resolved_args.append(arg)
                spec = MCPServerSpec(
                    name=name,
                    description=str(entry.get("description") or ""),
                    transport=str(entry.get("transport") or "stdio").strip().lower(),
                    command=cmd,
                    args=resolved_args,
                    env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
                    enabled=bool(entry.get("enabled", True)),
                    timeout_seconds=float(entry.get("timeout_seconds", 35.0)),
                )
                self._servers[name] = spec

    def reload_config(self) -> None:
        with self._lock:
            self._tools_cache.clear()
            self._resources_cache.clear()
            self._status_cache.clear()
            self._load_config()

    def _build_stdio_params(self, spec: MCPServerSpec) -> StdioServerParameters:
        merged_env = dict(os.environ)
        merged_env["PYTHONIOENCODING"] = "utf-8"
        merged_env.update(spec.env)
        return StdioServerParameters(
            command=spec.command,
            args=spec.args,
            env=merged_env,
        )

    @staticmethod
    def _extract_call_text(result) -> str:
        """Flatten MCP CallToolResult content blocks into a single text payload."""
        content = getattr(result, "content", None) or []
        parts: list[str] = []
        for block in content:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(str(text))
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()

    async def adiscover_server(self, server_name: str, *, force_refresh: bool = False) -> dict[str, Any]:
        """Connect to a configured MCP server via stdio JSON-RPC and discover its tools & resources."""
        with self._lock:
            spec = self._servers.get(server_name)
            if spec is None:
                raise KeyError(f"Unknown MCP server: {server_name}")
            if not force_refresh and server_name in self._status_cache:
                return dict(self._status_cache[server_name])

        if not spec.enabled:
            info = {
                "name": spec.name,
                "description": spec.description,
                "transport": spec.transport,
                "enabled": False,
                "status": "disabled",
                "tools": [],
                "resources": [],
                "error": None,
            }
            with self._lock:
                self._status_cache[server_name] = info
            return dict(info)

        if spec.transport != "stdio":
            info = {
                "name": spec.name,
                "description": spec.description,
                "transport": spec.transport,
                "enabled": True,
                "status": "unsupported_transport",
                "tools": [],
                "resources": [],
                "error": f"Unsupported MCP transport: {spec.transport}",
            }
            with self._lock:
                self._status_cache[server_name] = info
            return dict(info)

        t0 = time.perf_counter()
        params = self._build_stdio_params(spec)
        try:
            async def _probe():
                async with stdio_client(params) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        tools_resp = await session.list_tools()
                        try:
                            res_resp = await session.list_resources()
                            resources = [
                                {
                                    "uri": str(getattr(r, "uri", "")),
                                    "name": str(getattr(r, "name", "")),
                                    "description": str(getattr(r, "description", "") or ""),
                                }
                                for r in (getattr(res_resp, "resources", None) or [])
                            ]
                        except Exception:
                            resources = []
                        discovered = [
                            MCPDiscoveredTool(
                                server=spec.name,
                                name=str(t.name),
                                description=str(t.description or ""),
                                input_schema=dict(getattr(t, "inputSchema", None) or {}),
                            )
                            for t in (getattr(tools_resp, "tools", None) or [])
                        ]
                        return discovered, resources

            discovered_tools, resources = await asyncio.wait_for(_probe(), timeout=spec.timeout_seconds)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            info = {
                "name": spec.name,
                "description": spec.description,
                "transport": spec.transport,
                "enabled": True,
                "status": "connected",
                "latency_ms": latency_ms,
                "tool_count": len(discovered_tools),
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.input_schema,
                    }
                    for t in discovered_tools
                ],
                "resources": resources,
                "error": None,
            }
            with self._lock:
                self._tools_cache[server_name] = discovered_tools
                self._resources_cache[server_name] = resources
                self._status_cache[server_name] = info
            return dict(info)
        except Exception as exc:
            logger.warning("MCP discovery failed for server '%s': %s", server_name, exc)
            info = {
                "name": spec.name,
                "description": spec.description,
                "transport": spec.transport,
                "enabled": True,
                "status": "error",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tool_count": 0,
                "tools": [],
                "resources": [],
                "error": str(exc),
            }
            with self._lock:
                self._status_cache[server_name] = info
            return dict(info)

    async def alist_servers(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            names = list(self._servers.keys())
        results = []
        for name in names:
            results.append(await self.adiscover_server(name, force_refresh=force_refresh))
        return results

    async def acall_tool(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        server_name: str = "aurora-tools",
        timeout_seconds: Optional[float] = None,
    ) -> dict[str, Any]:
        """Execute a tool over MCP JSON-RPC and parse JSON payloads when returned."""
        with self._lock:
            spec = self._servers.get(server_name)
        if spec is None or not spec.enabled:
            return {"ok": False, "error": f"MCP server '{server_name}' is not configured or disabled."}

        params = self._build_stdio_params(spec)
        timeout = float(timeout_seconds or spec.timeout_seconds)
        t0 = time.perf_counter()

        try:
            async def _invoke():
                async with stdio_client(params) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return await session.call_tool(tool_name, arguments=arguments or {})

            result = await asyncio.wait_for(_invoke(), timeout=timeout)
            raw_text = self._extract_call_text(result)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            is_error = bool(getattr(result, "isError", False))

            parsed: Any = None
            if raw_text:
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError:
                    parsed = None

            if isinstance(parsed, dict):
                parsed.setdefault("mcp_server", server_name)
                parsed.setdefault("mcp_tool", tool_name)
                parsed.setdefault("mcp_latency_ms", latency_ms)
                if is_error:
                    parsed["ok"] = False
                return parsed

            return {
                "ok": not is_error,
                "text": raw_text,
                "mcp_server": server_name,
                "mcp_tool": tool_name,
                "mcp_latency_ms": latency_ms,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"MCP call '{server_name}.{tool_name}' failed: {exc}",
                "mcp_server": server_name,
                "mcp_tool": tool_name,
                "mcp_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def call_tool_sync(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        server_name: str = "aurora-tools",
        timeout_seconds: Optional[float] = None,
    ) -> dict[str, Any]:
        """Synchronous wrapper safe to invoke from worker threads (including inside LangGraph nodes)."""
        try:
            asyncio.get_running_loop()
            in_running_loop = True
        except RuntimeError:
            in_running_loop = False

        if not in_running_loop:
            return asyncio.run(
                self.acall_tool(
                    tool_name,
                    arguments,
                    server_name=server_name,
                    timeout_seconds=timeout_seconds,
                )
            )

        # Spawn a dedicated event loop in a helper thread if invoked from an active event loop.
        box: dict[str, Any] = {}

        def _runner():
            box["result"] = asyncio.run(
                self.acall_tool(
                    tool_name,
                    arguments,
                    server_name=server_name,
                    timeout_seconds=timeout_seconds,
                )
            )

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        t.join(timeout=float(timeout_seconds or 40.0) + 5.0)
        return box.get("result") or {"ok": False, "error": "MCP sync invocation timed out."}


mcp_gateway = MCPClientGateway()
