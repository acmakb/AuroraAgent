"""P0 storage tests: verify append-only persistence, rolling summary preservation, and N+1 elimination."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import event

from agents import runtime as agent_module
from db.models import ChatMessage, ChatSession, User


def test_append_turn_preserves_historical_rag_trace_timestamps_and_ids(isolated_db):
    """Subsequent turns must append new rows without deleting or mutating prior turns' rag_trace or timestamps."""
    SessionLocal = isolated_db["SessionLocal"]
    storage = isolated_db["storage"]

    db = SessionLocal()
    db.add(User(username="alice", password_hash="hash", role="user"))
    db.commit()
    db.close()

    t1_h = datetime(2026, 12, 18, 10, 0, 0)
    t1_a = datetime(2026, 12, 18, 10, 0, 5)
    t2_h = datetime(2026, 12, 18, 10, 5, 0)
    t2_a = datetime(2026, 12, 18, 10, 5, 4)
    t3_h = datetime(2026, 12, 18, 10, 10, 0)
    t3_a = datetime(2026, 12, 18, 10, 10, 3)

    trace_1 = {"tool_used": True, "tool_name": "search_knowledge_base", "query": "turn 1"}
    trace_2 = {"tool_used": True, "tool_name": "search_web", "web_search_query": "turn 2"}

    turn1 = storage.append_turn(
        "alice", "s1", "q1", "a1", human_timestamp=t1_h, ai_timestamp=t1_a, rag_trace=trace_1
    )
    turn2 = storage.append_turn(
        "alice", "s1", "q2", "a2", human_timestamp=t2_h, ai_timestamp=t2_a, rag_trace=trace_2
    )
    turn3 = storage.append_turn(
        "alice", "s1", "q3", "a3", human_timestamp=t3_h, ai_timestamp=t3_a, rag_trace=None
    )

    # Verify DB primary keys of Turn 1 and Turn 2 never changed (true append-only).
    db = SessionLocal()
    rows = db.query(ChatMessage).order_by(ChatMessage.id.asc()).all()
    db.close()

    assert [r.id for r in rows] == [
        turn1[0]["id"],
        turn1[1]["id"],
        turn2[0]["id"],
        turn2[1]["id"],
        turn3[0]["id"],
        turn3[1]["id"],
    ]

    # Verify all historical timestamps and rag_traces are completely intact.
    messages = storage.get_session_messages("alice", "s1")
    assert len(messages) == 6
    assert messages[0]["timestamp"] == t1_h.isoformat()
    assert messages[1]["timestamp"] == t1_a.isoformat()
    assert messages[1]["rag_trace"] == trace_1
    assert messages[2]["timestamp"] == t2_h.isoformat()
    assert messages[3]["timestamp"] == t2_a.isoformat()
    assert messages[3]["rag_trace"] == trace_2
    assert messages[4]["timestamp"] == t3_h.isoformat()
    assert messages[5]["timestamp"] == t3_a.isoformat()
    assert messages[5]["rag_trace"] is None


def test_rolling_summary_compacts_model_context_without_deleting_history(isolated_db, monkeypatch):
    """When unsummarized messages exceed threshold, summary is stored in session metadata while all DB history stays intact."""
    SessionLocal = isolated_db["SessionLocal"]
    storage = isolated_db["storage"]
    monkeypatch.setattr(agent_module, "storage", storage)
    monkeypatch.setattr(agent_module, "MAX_UNSUMMARIZED_MESSAGES", 4)
    monkeypatch.setattr(agent_module, "SUMMARY_BATCH_SIZE", 4)
    monkeypatch.setattr(agent_module, "summarize_old_messages", lambda _llm, msgs: f"SUMMARY_OF_{len(msgs)}_MSGS")

    db = SessionLocal()
    db.add(User(username="bob", password_hash="hash", role="user"))
    db.commit()
    db.close()

    for i in range(3):  # 6 messages > threshold 4
        storage.append_turn(
            "bob",
            "long_sess",
            f"user_{i}",
            f"assistant_{i}",
            rag_trace={"tool_used": True, "tool_name": "search_web", "turn": i},
        )

    history_for_model, meta_updates = agent_module._prepare_model_history("bob", "long_sess")

    assert meta_updates is not None
    assert meta_updates["summary"] == "SUMMARY_OF_4_MSGS"
    # Model receives [SystemMessage(summary), user_2, assistant_2]
    assert len(history_for_model) == 3
    assert history_for_model[0].type == "system"
    assert "SUMMARY_OF_4_MSGS" in history_for_model[0].content
    assert history_for_model[1].content == "user_2"
    assert history_for_model[2].content == "assistant_2"

    # Full chat history and all historical rag_traces remain completely intact for UI viewing.
    full_history = storage.get_session_messages("bob", "long_sess")
    assert len(full_history) == 6
    assert full_history[1]["rag_trace"]["turn"] == 0
    assert full_history[3]["rag_trace"]["turn"] == 1
    assert full_history[5]["rag_trace"]["turn"] == 2


def test_list_session_infos_uses_single_sql_query_no_n_plus_1(isolated_db):
    """Listing N sessions with message counts must execute exactly 1 SQL query (eliminating N+1)."""
    SessionLocal = isolated_db["SessionLocal"]
    engine = isolated_db["engine"]
    storage = isolated_db["storage"]

    db = SessionLocal()
    user = User(username="charlie", password_hash="hash", role="user")
    db.add(user)
    db.flush()

    base_time = datetime(2026, 12, 18, 9, 0, 0)
    expected_counts = {}
    for idx in range(12):
        sess = ChatSession(
            user_id=user.id,
            session_id=f"session_{idx:02d}",
            metadata_json={},
            updated_at=base_time + timedelta(minutes=idx),
        )
        db.add(sess)
        db.flush()
        msg_total = idx % 4  # Includes 0-message sessions!
        expected_counts[sess.session_id] = msg_total
        for m in range(msg_total):
            db.add(
                ChatMessage(
                    session_ref_id=sess.id,
                    message_type="human" if m % 2 == 0 else "ai",
                    content=f"msg_{m}",
                    timestamp=base_time + timedelta(minutes=idx, seconds=m),
                )
            )
    db.commit()
    db.close()

    isolated_db["cache"].clear()

    executed_sql: list[str] = []

    def _count_sql(conn, cursor, statement, parameters, context, executemany):
        executed_sql.append(statement)

    event.listen(engine, "before_cursor_execute", _count_sql)
    try:
        sessions = storage.list_session_infos("charlie")
    finally:
        event.remove(engine, "before_cursor_execute", _count_sql)

    assert len(executed_sql) == 1, f"Expected 1 SQL query, got {len(executed_sql)}: {executed_sql}"
    assert len(sessions) == 12
    # Ordered descending by updated_at
    assert sessions[0]["session_id"] == "session_11"
    assert sessions[-1]["session_id"] == "session_00"
    for item in sessions:
        assert item["message_count"] == expected_counts[item["session_id"]]
