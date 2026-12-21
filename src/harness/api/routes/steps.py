"""Server-Sent Events route for real-time step streaming.

This endpoint consumes the SAME Redis *stream* (``harness:events:{run_id}``)
that the agent event sink (``harness.workers.agent_worker._RedisStreamEventSink``)
and ``harness.observability.event_bus.EventBus`` write to via ``XADD``.  It uses
the same blocking ``XREAD`` loop as ``runs.py:stream_run_events`` so there is a
single source of truth for run events — no separate pub/sub channel.

It surfaces step-level events (step_start/step_end/tool_call/llm_call/
token_delta/feedback/run_end) using allowlisted metadata. Text payloads, including token deltas, are omitted.
"""

from __future__ import annotations

import json
from typing import Any, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from starlette.responses import StreamingResponse

from harness.api.deps import get_current_tenant, get_redis

router = APIRouter()

async def _event_generator(
    run_id: str,
    redis: Any,
    request: Request,
    timeout: float,
) -> AsyncGenerator[str, None]:
    """Async generator that yields Server-Sent Events for a run.

    Reads the Redis *stream* for this run via blocking ``XREAD`` (the same
    transport used by ``/runs/{id}/stream``) and yields JSON-serialised
    StepEvent payloads.  A terminal event (run_end/completed/failed/
    cancelled/budget_exceeded) or a client disconnect closes the stream.

    Args:
        run_id:  The run to stream events for.
        redis:   Async Redis client.
        request: The HTTP request (used for disconnect detection).
        timeout: Maximum seconds to keep the connection open.

    Yields:
        SSE-formatted strings.
    """
    from harness.observability.sse import cursor, stream
    async for event in stream(redis, run_id, request, timeout, cursor(request.headers.get("Last-Event-ID"))):
        yield event


@router.get("/{run_id}/steps")
async def stream_run_steps(
    run_id: str,
    request: Request,
    tenant_id: str = Depends(get_current_tenant),
    redis: Any = Depends(get_redis),
    timeout: float = Query(default=300.0, ge=1.0, le=3600.0),
) -> StreamingResponse:
    """Stream real-time step events for a run via Server-Sent Events.

    The stream reads the Redis *stream* keyed by run_id
    (``harness:events:{run_id}``).  The agent event sink XADDs StepEvent JSON
    objects to this stream as the agent executes; this endpoint forwards every
    event (step_start/step_end/tool_call/llm_call/token_delta/feedback/run_end).
    A ``[DONE]`` sentinel is sent when the run reaches a terminal state or the
    connection times out.

    Args:
        run_id:    The run to stream.
        request:   FastAPI request object (for disconnect detection).
        tenant_id: Extracted from JWT.
        redis:     Redis client.
        timeout:   Maximum seconds to keep the connection open (default 300).

    Returns:
        text/event-stream response.

    Raises:
        404 if the run is not found (or the run record is corrupt — fail closed).
        403 if the run belongs to another tenant.
    """
    # Validate run exists and belongs to tenant.
    run_key = f"harness:run:{run_id}"
    raw = await redis.get(run_key)
    if raw is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run not found: {run_id}",
        )

    try:
        run_data = json.loads(raw if isinstance(raw, str) else raw.decode())
        record_tenant = run_data.get("tenant_id")
    except (ValueError, KeyError, AttributeError):
        # Corrupt or non-JSON run record — fail closed (404) rather than
        # skipping the ownership check and serving the stream anyway.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run not found: {run_id}",
        )
    if record_tenant != tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    from harness.observability.sse import cursor
    cursor(request.headers.get("Last-Event-ID"))
    return StreamingResponse(
        _event_generator(run_id, redis, request, timeout),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
            "Connection": "keep-alive",
        },
    )
