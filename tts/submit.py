"""Shared TTS submission: validate, resolve the voice, gate egress, persist.

Both entry points — `POST /tts` (routes/tts.py) and the MCP `create_job`
tool with `task_type="tts"` (mcp_server.py) — go through `create_tts_job`,
so a voice alias, the ElevenLabs sensitivity gate and the job metadata the
executor dispatches on (`tts_engine`) are identical however the job arrives.
Before this existed the MCP path skipped voice resolution entirely and every
connector TTS job synthesized on the Piper default.

Enqueueing stays with the caller: each surface has its own queue handle (and
its own test seam) and its own way of reporting a queue outage.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import get_settings
from models.client import ClientApp
from models.job import Job
from models.types import JobStatus, Sensitivity
from tts.voices import (
    ResolvedVoice,
    UnknownVoice,
    cloud_tts_block_reason,
    resolve_voice_full,
)


class TTSSubmitError(ValueError):
    """A TTS request refused before any job row exists. `status_code` is the
    HTTP status the REST route should answer with; MCP surfaces the message."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


async def create_tts_job(
    session: AsyncSession,
    *,
    client: ClientApp,
    text: str,
    voice: str | None,
    sensitivity: Sensitivity,
) -> tuple[Job, ResolvedVoice]:
    """Validate and persist a pending TTS job. Raises TTSSubmitError."""
    settings = get_settings()
    if not text:
        raise TTSSubmitError("text must not be empty")
    if len(text) > settings.tts_max_chars:
        raise TTSSubmitError(
            f"text exceeds TTS_MAX_CHARS={settings.tts_max_chars}; "
            "split into smaller chunks (caller is responsible for stitching)",
            status_code=413,
        )
    # Resolve logical voice names (#51) — a registered alias wins, a literal
    # installed voice file still passes through, anything else is refused
    # with the known names so a typo can't silently synthesize the default.
    try:
        resolved = await resolve_voice_full(
            session,
            requested=voice,
            client_id=client.id,
            default_voice=settings.tts_default_voice,
            voices_dir=Path(settings.tts_voices_dir),
        )
    except UnknownVoice as e:
        raise TTSSubmitError(
            f"unknown voice {e.requested!r}; known voices: {', '.join(e.known)}"
        ) from e
    if reason := cloud_tts_block_reason(resolved.engine, sensitivity, client):
        raise TTSSubmitError(reason)

    metadata: dict = {"tts_engine": resolved.engine}
    if resolved.alias_name:
        metadata["voice_alias"] = resolved.alias_name
    job = Job(
        client_app_id=client.id,
        task_type="tts",
        sensitivity=sensitivity.value,
        priority=5,
        prompt=text,
        system_prompt="",
        model_requested=resolved.voice,
        status=JobStatus.PENDING.value,
        job_metadata=metadata,
    )
    session.add(job)
    await session.commit()
    await session.refresh(job)
    return job, resolved
