"""Multi-Knowledge-Base and MCP server status schemas."""

from typing import List, Optional

from pydantic import BaseModel


class MCPToolSummary(BaseModel):
    name: str
    description: str
    input_schema: dict = {}


class MCPServerStatus(BaseModel):
    name: str
    description: str = ""
    transport: str = "stdio"
    enabled: bool = True
    status: str
    latency_ms: Optional[float] = None
    tool_count: int = 0
    tools: List[MCPToolSummary] = []
    resources: List[dict] = []
    error: Optional[str] = None


class MCPServerListResponse(BaseModel):
    enabled: bool
    servers: List[MCPServerStatus]


class KnowledgeBaseCreateRequest(BaseModel):
    name: str
    description: Optional[str] = ""
    is_public: Optional[bool] = True
    kb_id: Optional[str] = None


class KnowledgeBaseInfo(BaseModel):
    kb_id: str
    name: str
    description: str = ""
    owner_username: str
    is_public: bool = True
    document_count: int = 0
    chunk_count: int = 0
    created_at: str = ""
    updated_at: str = ""


class KnowledgeBaseListResponse(BaseModel):
    knowledge_bases: List[KnowledgeBaseInfo]


class KnowledgeBaseDeleteResponse(BaseModel):
    kb_id: str
    chunks_deleted: int
    message: str
