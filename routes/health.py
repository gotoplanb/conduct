from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends
from rq import Worker
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_session
from worker.queue import get_redis

router = APIRouter()


def _live_workers() -> int | None:
    """rq workers register in Redis with a heartbeat TTL, so a dead worker
    drops out of this count on its own. None means Redis itself is down."""
    try:
        return Worker.count(connection=get_redis())
    except Exception:
        return None


@router.get("/health")
async def health(session: Annotated[AsyncSession, Depends(get_session)]) -> dict:
    db_ok = True
    oldest_pending_s: int | None = None
    try:
        await session.execute(text("SELECT 1"))
        oldest = await session.scalar(
            text("SELECT min(created_at) FROM jobs WHERE status = 'pending'")
        )
        if oldest is not None:
            oldest_pending_s = int((datetime.now(UTC) - oldest).total_seconds())
    except Exception:
        db_ok = False
    workers = _live_workers()
    healthy = db_ok and bool(workers)
    return {
        "status": "ok" if healthy else "degraded",
        "database": db_ok,
        # Queued jobs (async, local non-resident, media) only run when a
        # worker is alive. The worker exiting cleanly once left jobs pending
        # for two weeks with /health still green.
        "workers": workers,
        "oldest_pending_s": oldest_pending_s,
    }
