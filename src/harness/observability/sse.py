"""Shared, resumable run stream. State remains authoritative, not stream EOF."""
import asyncio
import json
import re
from fastapi import HTTPException
from harness.observability.safe_payload import payload

TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted', 'budget_exceeded'}


def cursor(value):
    if value is not None and (len(value) > 50 or not re.fullmatch(r'\d+-\d+', value)):
        raise HTTPException(400, 'INVALID_EVENT_CURSOR')
    return value or '0-0'


def encode(data, event_id=None):
    return (f'id: {event_id}\n' if event_id else '') + 'data: ' + json.dumps(data) + '\n\n'


async def stream(redis, run_id, request, timeout, last_id):
    key = f'harness:events:{run_id}'
    deadline = asyncio.get_running_loop().time() + timeout
    yield 'retry: 2000\n\n'
    try:
        first = await redis.xrange(key, count=1)
        if last_id != '0-0' and (not first or tuple(map(int, last_id.split('-'))) <
                tuple(map(int, _text(first[0][0]).split('-')))):
            yield encode({'event_type': 'history_gap', 'status_url': f'/runs/{run_id}'})
        while asyncio.get_running_loop().time() < deadline:
            if request is not None and await request.is_disconnected():
                return
            entries = await redis.xread({key: last_id}, count=50, block=1000)
            for _, rows in entries:
                for msg_id, fields in rows:
                    last_id = _text(msg_id)
                    fields = {_text(k): _text(v) for k, v in fields.items()}
                    kind = fields.get('event_type', '')
                    allowed = TERMINAL | {'started', 'llm_call', 'tool_call', 'run_end', 'step_start',
                        'step_end', 'evidence_batch_processed', 'node_reused', 'execution_started', 'feedback', 'token_delta'}
                    try:
                        body = payload(json.loads(fields.get('payload', '{}')))
                    except (ValueError, TypeError):
                        body = {'error_code': 'EVENT_DATA_INVALID'}
                    yield encode({'run_id': run_id, 'event_type': kind if kind in allowed else 'observation',
                                  'payload': body}, last_id)
            # Drain all retained rows before returning the authoritative terminal state.
            if entries and sum(len(rows) for _, rows in entries) >= 50:
                continue
            raw = await redis.get(f'harness:run:{run_id}')
            record = json.loads(raw) if raw else {}
            if record.get('status') in TERMINAL:
                yield encode({'event_type': 'stream_end', 'run_status': record['status'],
                              'status_url': f'/runs/{run_id}'})
                return
        yield encode({'event_type': 'stream_timeout', 'status_url': f'/runs/{run_id}'})
    except Exception:
        yield encode({'event_type': 'unavailable', 'error_code': 'EVENT_STORE_UNAVAILABLE',
                      'status_url': f'/runs/{run_id}'})


def _text(value):
    return value.decode() if isinstance(value, bytes) else value
