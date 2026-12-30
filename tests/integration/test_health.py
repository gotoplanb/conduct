"""/health: database, live rq workers, and the oldest pending job."""

from rq import Worker

from models.job import Job
from models.types import JobStatus
from worker.queue import QUEUE_NAME


async def test_health_degraded_without_worker(client) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["database"] is True
    assert body["workers"] == 0
    assert body["status"] == "degraded"


async def test_health_ok_with_live_worker(client, fake_redis) -> None:
    Worker([QUEUE_NAME], connection=fake_redis).register_birth()
    body = (await client.get("/health")).json()
    assert body["workers"] == 1
    assert body["status"] == "ok"


async def test_health_reports_oldest_pending_job(client, db_session, seeded_client) -> None:
    db_session.add(
        Job(
            client_app_id=seeded_client[0].id, task_type="t-health", sensitivity="internal",
            priority=5, prompt="p", system_prompt="", status=JobStatus.PENDING.value,
        )
    )
    await db_session.commit()
    body = (await client.get("/health")).json()
    assert isinstance(body["oldest_pending_s"], int)
    assert body["oldest_pending_s"] >= 0
