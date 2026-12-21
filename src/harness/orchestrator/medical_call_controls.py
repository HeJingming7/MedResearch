"""Opt-in medical call admission. Redis WATCH serializes shared quota/probes.

Admission is not proof of a network send. Uncertain reservations are never
refunded/replayed. State has no TTL; only cache entries expire.
"""
import asyncio
import json
import os
from contextvars import ContextVar
from dataclasses import asdict

import httpx
from redis.exceptions import WatchError

from harness.orchestrator.medical_recovery import digest

ACTIVE_CONTROLS = ContextVar("medical_call_controls", default=None)


class ControlDenied(Exception):
    not_sent = True

    def __init__(self, code):
        self.code = code
        super().__init__(code)


class ControlUncertain(Exception):
    """A send boundary was entered; never classify this as a pre-send denial."""
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class ControlStopped(Exception):
    """Earlier HTTP requests completed; a subsequent request was never sent."""
    known_failure = True

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def configuration():
    if os.environ.get("HARNESS_MEDICAL_CALL_CONTROLS", "0") != "1":
        return None
    values = {"version": 1, "requests": 60, "window": 60,
              "failures": 5, "cooldown": 60, "probe_timeout": 60,
              "output_tokens": 65536, "cache_ttl": 3600}
    for key in tuple(values):
        if key != "version":
            values[key] = int(os.environ.get("HARNESS_MEDICAL_CONTROL_" + key.upper(), values[key]))
            if values[key] <= 0:
                raise ControlDenied("INVALID_CONTROL_CONFIG")
    values["route_fingerprint"] = digest({k: os.environ.get(k, "") for k in (
        "DEEPSEEK_MODELS", "DEEPSEEK_BASE_URL", "DEFAULT_MODEL",
        "HARNESS_RESEARCH_TOOL_CALLING", "HARNESS_RESEARCH_MCP")})
    return values


def _pack(value):
    return json.dumps({"value": value, "hash": digest(value)}, allow_nan=False)


def _unpack(raw):
    data = json.loads(raw)
    if data["hash"] != digest(data["value"]):
        raise ValueError("integrity")
    return data["value"]


class MedicalCallControls:
    def __init__(self, redis, tenant, workflow, config, *, redis_url=None):
        if not tenant or not workflow or not config or config.get("version") != 1:
            raise ControlDenied("INVALID_CONTROL_SCOPE")
        self.redis, self.tenant, self.workflow, self.config = redis, tenant, workflow, config
        self.redis_url = redis_url  # used only in trusted child environment, never persisted

    def key(self, resource):
        return "harness:medical_controls:v1:" + digest([self.tenant, resource])

    def operation(self, name):
        return digest([self.workflow, name])

    async def now(self):
        seconds, micros = await self.redis.time()
        return seconds + micros / 1_000_000

    async def change(self, resource, update):
        key = self.key(resource)
        try:
            for _ in range(32):
                async with self.redis.pipeline(transaction=True) as pipe:
                    try:
                        await pipe.watch(key)
                        raw = await pipe.get(key)
                        state = _unpack(raw) if raw else dict(config=digest(self.config), entries=[],
                            failures=0, open_until=0, probe=None, operations={})
                        if state["config"] != digest(self.config):
                            raise ControlDenied("CONTROL_CONFIG_MISMATCH")
                        result = update(state, await self.now())
                        pipe.multi()
                        pipe.set(key, _pack(state))
                        await pipe.execute()
                        # Optional index; failure cannot change send/retry decisions.
                        try:
                            # Same canonical hash; avoid importing approval/MLflow
                            # on the isolated MCP child's pre-send path.
                            await self.redis.sadd('harness:medical_observation_resources:v1:' +
                                digest([self.tenant, self.workflow]), resource)
                        except Exception:
                            pass
                        return result
                    except WatchError:
                        continue
            raise ControlDenied("CONTROL_CONTENTION")
        except ControlDenied:
            raise
        except Exception:
            raise ControlDenied("CONTROL_STORE_UNAVAILABLE") from None

    async def admit(self, resource, name, tokens=0):
        op = self.operation(name)
        def update(s, now):
            if op in s["operations"]:
                return "OPERATION_ALREADY_ATTEMPTED"
            s["entries"] = [e for e in s["entries"] if e[0] > now - self.config["window"]]
            reason = None
            probe = s["probe"]
            if probe:
                # A dead probe does not open the gate immediately: start a new cooldown.
                if now >= probe["expires"]:
                    s["probe"] = None
                    s["open_until"] = now + self.config["cooldown"]
                reason = "CIRCUIT_OPEN"
            elif s["open_until"] > now:
                reason = "CIRCUIT_OPEN"
            elif len(s["entries"]) >= self.config["requests"] or sum(e[1] for e in s["entries"]) + tokens > self.config["output_tokens"]:
                reason = "RATE_LIMITED"
            s["operations"][op] = dict(workflow=self.workflow, state="not_sent" if reason else "admitted",
                reason=reason, created_at=now)
            if not reason:
                s["entries"].append([now, tokens])
                if s["open_until"]:
                    s["probe"] = dict(owner=op, expires=now + self.config["probe_timeout"])
                    s["operations"][op]["probe"] = True
            return reason
        reason = await self.change(resource, update)
        if reason:
            raise ControlDenied(reason)
        return op

    async def wait_for_capacity(self, resource, tokens):
        """Read-only, bounded pacing BEFORE admission; never retry an operation.

        Admission still performs the atomic quota/circuit checks afterwards.
        A concurrent sender can consume capacity; in that case admission denies.
        """
        if type(tokens) is not int or not 0 <= tokens <= self.config["output_tokens"]:
            raise ControlDenied("INVALID_TOKEN_RESERVATION")
        try:
            deadline = await self.now() + self.config["window"] + 1
        except Exception:
            raise ControlDenied("CONTROL_STORE_UNAVAILABLE") from None
        for _ in range(self.config["requests"] + 1):
            try:
                raw = await self.redis.get(self.key(resource))
                if raw is None:
                    return
                state = _unpack(raw)
                if state["config"] != digest(self.config):
                    raise ControlDenied("CONTROL_CONFIG_MISMATCH")
                now = await self.now()
                if state["probe"] or state["open_until"] > now:
                    raise ControlDenied("CIRCUIT_OPEN")
                entries = sorted(e for e in state["entries"] if e[0] > now - self.config["window"])
                if len(entries) < self.config["requests"] and sum(e[1] for e in entries) + tokens <= self.config["output_tokens"]:
                    return
                delay = entries[0][0] + self.config["window"] - now + 0.01
                if now + delay > deadline:
                    raise ControlDenied("RATE_LIMIT_WAIT_EXCEEDED")
            except ControlDenied:
                raise
            except Exception:
                raise ControlDenied("CONTROL_STORE_UNAVAILABLE") from None
            await asyncio.sleep(delay)
        raise ControlDenied("RATE_LIMIT_WAIT_EXCEEDED")

    async def mark(self, resource, op, status, *, failure=False, reason=None, http_status=None, endpoint=None):
        def update(s, now):
            entry = s["operations"][op]
            entry.update(state=status, updated_at=now)
            if reason:
                entry["reason"] = reason
            if http_status is not None:
                entry['http_status'] = http_status
            if endpoint is not None:
                entry['endpoint'] = endpoint
            if status == "sending":
                if entry.get("sent_at") is not None:
                    raise ControlDenied("OPERATION_ALREADY_ATTEMPTED")
                probe = s["probe"]
                if now - entry["created_at"] >= self.config["window"] or (
                    entry.get("probe") and (not probe or probe["owner"] != op or now >= probe["expires"])
                ) or (not entry.get("probe") and s["open_until"] > now):
                    raise ControlDenied("ADMISSION_EXPIRED_OR_CIRCUIT_OPEN")
                entry["sent_at"] = now
                return
            probe = s["probe"]
            owns_probe = probe and probe["owner"] == op
            # Keep the outcome, but fence a probe whose ownership has expired.
            if entry.get("probe") and not owns_probe:
                return
            if failure:
                s["failures"] += 1
                if owns_probe or s["failures"] >= self.config["failures"]:
                    s["open_until"] = now + self.config["cooldown"]
            elif status == "completed" and (owns_probe or not s["open_until"] and not probe):
                s["failures"] = 0
                s["open_until"] = 0
            if owns_probe:
                if status != "completed" or now >= probe["expires"]:
                    s["open_until"] = now + self.config["cooldown"]
                s["probe"] = None
        await self.change(resource, update)

    async def allow_efetch_retry(self):
        """Only a settled first EFetch HTTP failure permits a second admission.

        This does not grant workflow recovery or replay. The fixed retry operation
        still passes execute/admit, including uniqueness, quota and breaker checks.
        """
        try:
            state = _unpack(await self.redis.get(self.key('http:ncbi:pubmed')))
            if state['config'] != digest(self.config):
                raise ControlDenied('CONTROL_CONFIG_MISMATCH')
            ops = state['operations']
            if any(o['state'] in {'admitted', 'sending', 'uncertain'} for o in ops.values() if o['workflow'] == self.workflow):
                raise ControlUncertain('PUBMED_HTTP_OUTCOME_UNKNOWN')
            first = ops.get(self.operation('pubmed:efetch.fcgi'), {})
            if (first.get('workflow') != self.workflow or first.get('state') != 'failed_known'
                    or first.get('http_status') not in {429, 502, 503, 504}
                    or first.get('endpoint') != 'efetch.fcgi'
                    or self.operation('pubmed:efetch.fcgi:attempt:2') in ops):
                raise ControlDenied('EFETCH_RETRY_NOT_ALLOWED')
        except (ControlDenied, ControlUncertain):
            raise
        except Exception:
            raise ControlUncertain('EFETCH_RETRY_STATE_UNVERIFIED') from None

    async def execute(self, resource, name, invoke, *, tokens=0, reserve=None, endpoint=None):
        if type(tokens) is not int or tokens < 0:
            raise ControlDenied("INVALID_TOKEN_RESERVATION")
        op = await self.admit(resource, name, tokens)
        sent = False
        async def send():
            nonlocal sent
            await self.mark(resource, op, "sending", endpoint=endpoint)
            sent = True  # conservative send boundary, not proof the peer received bytes
            return await invoke()
        try:
            result = await (reserve(send) if reserve else send())
        except (Exception, asyncio.CancelledError) as exc:
            upstream_status = (exc.response.status_code if isinstance(exc, httpx.HTTPStatusError)
                               else getattr(exc.__cause__, "status_code", None))
            failure = isinstance(exc, (httpx.TransportError, TimeoutError)) or (
                isinstance(exc, httpx.HTTPStatusError) and (exc.response.status_code == 429 or exc.response.status_code >= 500))
            failure = failure or getattr(getattr(exc, "failure_class", None), "value", "") in {"LLM_TIMEOUT", "LLM_RATE_LIMIT", "LLM_ERROR", "TOOL_TIMEOUT", "MCP_TOOL_ERROR"}
            if isinstance(upstream_status, int) and 400 <= upstream_status < 500 and upstream_status != 429:
                failure = False
            try:
                status = "not_sent" if not sent else "failed_known" if isinstance(upstream_status, int) else "uncertain"
                await self.mark(resource, op, status, failure=sent and failure,
                                reason=getattr(getattr(exc, "failure_class", None), "value", type(exc).__name__),
                                http_status=upstream_status, endpoint=endpoint)
            except Exception:
                if sent:
                    raise ControlUncertain("CONTROL_SETTLEMENT_UNCERTAIN") from None
                raise
            raise
        try:
            await self.mark(resource, op, "completed")
        except Exception:
            raise ControlUncertain("CONTROL_SETTLEMENT_UNCERTAIN") from None
        return result

    async def http_outcome(self):
        """Read child HTTP markers; IPC completion alone proves no HTTP outcome."""
        try:
            raw = await self.redis.get(self.key("http:ncbi:pubmed"))
            if not raw:
                return []
            return [op["state"] for op in _unpack(raw)["operations"].values() if op["workflow"] == self.workflow]
        except Exception:
            raise ControlUncertain("CHILD_HTTP_STATE_UNAVAILABLE") from None

    async def record_search_round(self, audit):
        """Persist bounded query provenance before/after sending, not a retry grant."""
        import copy
        value = copy.deepcopy(audit)
        if value.get("query_id") not in {"search-1", "search-2"}:
            raise ControlDenied("INVALID_SEARCH_ROUND")
        def update(state, now):
            rounds = state.setdefault("rounds", {})
            old = rounds.get(value["query_id"])
            if old is not None and (value["status"] == "sending" or old["status"] != "sending"
                    or any(old[k] != value[k] for k in ("query", "retmax"))):
                raise ControlDenied("SEARCH_ROUND_ALREADY_ATTEMPTED")
            rounds[value["query_id"]] = value
        await self.change("retrieval:pubmed:" + self.workflow, update)

    def cache_key(self, identity):
        return "harness:medical_exact:v1:" + digest([self.tenant, self.config, identity])

    async def cache_get(self, identity):
        try:
            raw = await self.redis.get(self.cache_key(identity))
            if not raw:
                return None
            data = _unpack(raw)
            if data["tenant"] != self.tenant or data["identity"] != identity or data["expires"] <= await self.now():
                return None
            return data["response"]
        except (ValueError, KeyError, TypeError):
            return None
        except Exception:
            raise ControlDenied("CONTROL_STORE_UNAVAILABLE") from None

    async def cache_put(self, identity, response):
        if response.tool_calls:
            raise ControlDenied("TOOL_RESPONSE_NOT_CACHEABLE")
        value = dict(tenant=self.tenant, identity=identity, response=asdict(response),
                     expires=await self.now() + self.config["cache_ttl"])
        try:
            await self.redis.set(self.cache_key(identity), _pack(value), ex=self.config["cache_ttl"])
        except Exception:
            raise ControlDenied("CONTROL_STORE_UNAVAILABLE") from None
