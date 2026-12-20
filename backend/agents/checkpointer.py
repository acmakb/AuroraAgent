"""PostgreSQL/SQLAlchemy-backed LangGraph Checkpointer supporting durable interrupt/resume (HITL)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    WRITES_IDX_MAP,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

from db import database as database_module
from db.models import (
    LangGraphCheckpoint,
    LangGraphCheckpointBlob,
    LangGraphCheckpointWrite,
)


class SQLAlchemyCheckpointSaver(BaseCheckpointSaver):
    """Durable LangGraph Checkpointer backed by SQLAlchemy (PostgreSQL in prod, SQLite in tests)."""

    def __init__(self, session_factory=None, *, serde=None):
        super().__init__(serde=serde)
        self._custom_session_factory = session_factory

    def _session(self):
        factory = self._custom_session_factory or database_module.SessionLocal
        return factory()

    def _load_blobs(
        self,
        db,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not versions:
            return {}
        channel_values: dict[str, Any] = {}
        rows = (
            db.query(LangGraphCheckpointBlob)
            .filter(
                LangGraphCheckpointBlob.thread_id == thread_id,
                LangGraphCheckpointBlob.checkpoint_ns == checkpoint_ns,
                LangGraphCheckpointBlob.channel.in_(list(versions.keys())),
            )
            .all()
        )
        blob_map = {(r.channel, r.version): (r.blob_type, r.blob_data) for r in rows}
        for channel, ver in versions.items():
            key = (str(channel), str(ver))
            saved = blob_map.get(key)
            if saved is None:
                continue
            blob_type, blob_data = saved
            if blob_type != "empty":
                channel_values[channel] = self.serde.loads_typed((blob_type, blob_data))
        return channel_values

    def _load_writes(
        self,
        db,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        rows = (
            db.query(LangGraphCheckpointWrite)
            .filter(
                LangGraphCheckpointWrite.thread_id == thread_id,
                LangGraphCheckpointWrite.checkpoint_ns == checkpoint_ns,
                LangGraphCheckpointWrite.checkpoint_id == checkpoint_id,
            )
            .order_by(LangGraphCheckpointWrite.task_id.asc(), LangGraphCheckpointWrite.idx.asc())
            .all()
        )
        return [
            (r.task_id, r.channel, self.serde.loads_typed((r.write_type, r.write_blob)))
            for r in rows
        ]

    def _row_to_tuple(self, db, row: LangGraphCheckpoint, config: Optional[RunnableConfig] = None) -> CheckpointTuple:
        checkpoint_data: Checkpoint = self.serde.loads_typed((row.checkpoint_type, row.checkpoint_blob))
        metadata_data: CheckpointMetadata = self.serde.loads_typed((row.metadata_type, row.metadata_blob))
        channel_values = self._load_blobs(
            db,
            row.thread_id,
            row.checkpoint_ns,
            checkpoint_data.get("channel_versions") or {},
        )
        pending_writes = self._load_writes(db, row.thread_id, row.checkpoint_ns, row.checkpoint_id)

        resolved_config: RunnableConfig = {
            "configurable": {
                "thread_id": row.thread_id,
                "checkpoint_ns": row.checkpoint_ns,
                "checkpoint_id": row.checkpoint_id,
            }
        }
        parent_config: Optional[RunnableConfig] = (
            {
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.parent_checkpoint_id,
                }
            }
            if row.parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config=resolved_config,
            checkpoint={**checkpoint_data, "channel_values": channel_values},
            metadata=metadata_data,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        db = self._session()
        try:
            q = db.query(LangGraphCheckpoint).filter(
                LangGraphCheckpoint.thread_id == thread_id,
                LangGraphCheckpoint.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id:
                row = q.filter(LangGraphCheckpoint.checkpoint_id == checkpoint_id).first()
            else:
                row = q.order_by(LangGraphCheckpoint.checkpoint_id.desc()).first()
            if row is None:
                return None
            return self._row_to_tuple(db, row, config)
        finally:
            db.close()

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        db = self._session()
        try:
            q = db.query(LangGraphCheckpoint)
            if config:
                configurable = config.get("configurable") or {}
                if "thread_id" in configurable:
                    q = q.filter(LangGraphCheckpoint.thread_id == str(configurable["thread_id"]))
                if "checkpoint_ns" in configurable:
                    q = q.filter(LangGraphCheckpoint.checkpoint_ns == str(configurable["checkpoint_ns"]))
                if cid := get_checkpoint_id(config):
                    q = q.filter(LangGraphCheckpoint.checkpoint_id == cid)
            if before and (before_id := get_checkpoint_id(before)):
                q = q.filter(LangGraphCheckpoint.checkpoint_id < before_id)

            q = q.order_by(LangGraphCheckpoint.checkpoint_id.desc())
            rows = q.all()

            emitted = 0
            for row in rows:
                tup = self._row_to_tuple(db, row)
                if filter and not all(tup.metadata.get(k) == v for k, v in filter.items()):
                    continue
                yield tup
                emitted += 1
                if limit is not None and emitted >= limit:
                    break
        finally:
            db.close()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(c["id"])
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        values: dict[str, Any] = c.pop("channel_values", {})  # type: ignore[misc]
        cp_type, cp_blob = self.serde.dumps_typed(c)
        md_type, md_blob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        db = self._session()
        try:
            for channel, ver in new_versions.items():
                if channel in values:
                    b_type, b_data = self.serde.dumps_typed(values[channel])
                else:
                    b_type, b_data = ("empty", b"")

                db.merge(
                    LangGraphCheckpointBlob(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        channel=str(channel),
                        version=str(ver),
                        blob_type=b_type,
                        blob_data=b_data,
                    )
                )

            db.merge(
                LangGraphCheckpoint(
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint_id,
                    parent_checkpoint_id=str(parent_checkpoint_id) if parent_checkpoint_id else None,
                    checkpoint_type=cp_type,
                    checkpoint_blob=cp_blob,
                    metadata_type=md_type,
                    metadata_blob=md_blob,
                )
            )
            db.commit()
        finally:
            db.close()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        db = self._session()
        try:
            for seq_idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, seq_idx)
                if mapped_idx >= 0:
                    existing = (
                        db.query(LangGraphCheckpointWrite)
                        .filter(
                            LangGraphCheckpointWrite.thread_id == thread_id,
                            LangGraphCheckpointWrite.checkpoint_ns == checkpoint_ns,
                            LangGraphCheckpointWrite.checkpoint_id == checkpoint_id,
                            LangGraphCheckpointWrite.task_id == task_id,
                            LangGraphCheckpointWrite.idx == mapped_idx,
                        )
                        .first()
                    )
                    if existing is not None:
                        continue

                w_type, w_blob = self.serde.dumps_typed(value)
                db.merge(
                    LangGraphCheckpointWrite(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        task_id=str(task_id),
                        idx=int(mapped_idx),
                        channel=str(channel),
                        write_type=w_type,
                        write_blob=w_blob,
                        task_path=str(task_path or ""),
                    )
                )
            db.commit()
        finally:
            db.close()

    def delete_thread(self, thread_id: str) -> None:
        tid = str(thread_id)
        db = self._session()
        try:
            db.query(LangGraphCheckpointWrite).filter(
                LangGraphCheckpointWrite.thread_id == tid
            ).delete(synchronize_session=False)
            db.query(LangGraphCheckpointBlob).filter(
                LangGraphCheckpointBlob.thread_id == tid
            ).delete(synchronize_session=False)
            db.query(LangGraphCheckpoint).filter(
                LangGraphCheckpoint.thread_id == tid
            ).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)
