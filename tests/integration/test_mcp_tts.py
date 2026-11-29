"""MCP create_job(task_type="tts") goes through the same submit path as
POST /tts: voice names resolve, the ElevenLabs gate applies, and the job
carries the `tts_engine` metadata the executor dispatches on. Regression for
connector TTS jobs silently synthesizing on the Piper default."""

from __future__ import annotations

import contextlib
from uuid import UUID

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import mcp_server
from mcp_server import create_job, list_task_types, list_voices
from models.client import ClientApp
from models.job import Job
from models.voice import VoiceAlias
from secrets_box import encrypt

_VOICE = "cjVigY5qzO86Huf0OWal"
_ALIAS = "t-mcp-narrator"


@pytest_asyncio.fixture
def mcp_sessionmaker(db_conn, monkeypatch):
    maker = async_sessionmaker(
        bind=db_conn,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
        class_=AsyncSession,
    )
    monkeypatch.setattr(mcp_server, "SessionLocal", maker)
    return maker


@pytest.fixture
def fake_queue(monkeypatch):
    class _Q:
        def __init__(self) -> None:
            self.calls: list = []

        def enqueue(self, *a, **k) -> None:
            self.calls.append((a, k))

    q = _Q()
    monkeypatch.setattr(mcp_server, "get_queue", lambda: q)
    return q


@contextlib.contextmanager
def principal(client_app: ClientApp):
    token = mcp_server._principal.set(
        {"client_app_id": client_app.id, "client_app_name": client_app.name}
    )
    try:
        yield
    finally:
        mcp_server._principal.reset(token)


async def _setup(db_session, capp, *, key=True) -> None:
    db_session.add(
        VoiceAlias(name=_ALIAS, engine="elevenlabs", voice_file=_VOICE, notes="test narrator")
    )
    if key:
        capp.elevenlabs_api_key_encrypted = encrypt("xi-test-key")
    await db_session.commit()


@pytest.mark.parametrize("via", ["arg", "inputs"])
async def test_tts_voice_alias_resolves_to_elevenlabs(
    db_session, seeded_client, mcp_sessionmaker, fake_queue, secrets_key, via
) -> None:
    capp, _ = seeded_client
    await _setup(db_session, capp)
    kwargs = {"voice": _ALIAS} if via == "arg" else {"inputs": {"voice": _ALIAS}}
    with principal(capp):
        out = await create_job(task_type="tts", prompt="hello", sensitivity="public", **kwargs)

    assert out["engine"] == "elevenlabs"
    assert out["voice_alias"] == _ALIAS
    assert out["expected_output_url"] == f"/output/{out['job_id']}.mp3"
    assert len(fake_queue.calls) == 1
    job = await db_session.get(Job, UUID(out["job_id"]))
    assert job.model_requested == _VOICE
    assert job.sensitivity == "public"
    assert job.job_metadata == {"tts_engine": "elevenlabs", "voice_alias": _ALIAS}


async def test_tts_default_internal_is_gated_for_cloud_voice(
    db_session, seeded_client, mcp_sessionmaker, fake_queue, secrets_key
) -> None:
    capp, _ = seeded_client
    await _setup(db_session, capp)
    with principal(capp), pytest.raises(ValueError, match="allow_cloud_for_internal"):
        await create_job(task_type="tts", prompt="hello", voice=_ALIAS)
    assert fake_queue.calls == []


async def test_tts_unknown_voice_is_refused(
    seeded_client, mcp_sessionmaker, fake_queue
) -> None:
    with principal(seeded_client[0]), pytest.raises(ValueError, match="unknown voice"):
        await create_job(task_type="tts", prompt="hello", voice="no-such-voice")
    assert fake_queue.calls == []


async def test_tts_without_voice_uses_piper_default(
    db_session, seeded_client, mcp_sessionmaker, fake_queue
) -> None:
    with principal(seeded_client[0]):
        out = await create_job(task_type="tts", prompt="hello")
    assert out["engine"] == "piper"
    job = await db_session.get(Job, UUID(out["job_id"]))
    assert job.job_metadata == {"tts_engine": "piper"}


async def test_tts_is_discoverable(db_session, seeded_client, mcp_sessionmaker) -> None:
    capp, _ = seeded_client
    await _setup(db_session, capp, key=False)
    with principal(capp):
        types = await list_task_types()
        before = {v["name"]: v for v in await list_voices()}
    assert any(t["task_type"] == "tts" for t in types)
    assert before[_ALIAS]["engine"] == "elevenlabs"
    assert before[_ALIAS]["notes"] == "test narrator"
    assert before[_ALIAS]["usable"] is False


async def test_list_voices_usable_with_key(
    db_session, seeded_client, mcp_sessionmaker, secrets_key
) -> None:
    capp, _ = seeded_client
    await _setup(db_session, capp)
    with principal(capp):
        voices = {v["name"]: v for v in await list_voices()}
    assert voices[_ALIAS]["usable"] is True
