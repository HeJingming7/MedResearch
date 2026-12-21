"""Opt-in Review regeneration. All state lives in the owned B10 checkpoint.

Money uses integer nano-USD. Rates must be trusted conservative per-token
ceilings (including cache misses); this module never discovers/guesses prices.
"""
from datetime import datetime, timezone
from dataclasses import asdict
import json
import os

from harness.orchestrator.medical_recovery import digest, RecoveryError
from harness.orchestrator.medical_call_controls import ControlDenied


def budget_configuration(environment_key="HARNESS_REVIEW_REGEN_BUDGET"):
    raw = os.environ.get(environment_key)
    if not raw:
        return None
    try:
        p = json.loads(raw)
        required = {"provider", "model", "price_source", "valid_until", "input_nusd",
                    "output_nusd", "workflow_nusd", "extra_nusd", "max_input_tokens",
                    "max_output_tokens", "max_requests"}
        if set(p) != required:
            raise ValueError()
        for key in required - {"provider", "model", "price_source", "valid_until"}:
            if type(p[key]) is not int or p[key] <= 0:
                raise ValueError()
        if any(not isinstance(p[k], str) or not p[k] for k in ("provider", "model", "price_source")):
            raise ValueError()
        expiry = datetime.fromisoformat(p["valid_until"])
        if expiry.tzinfo is None:
            raise ValueError()
        return p
    except (ValueError, TypeError, KeyError):
        raise ControlDenied("INVALID_REGEN_BUDGET") from None


class ReviewRegenerationGovernance:
    def __init__(self, recovery, policy, *, agent_type="review"):
        if agent_type not in {"review", "analysis"}:
            raise ControlDenied("INVALID_REGEN_AGENT")
        self.recovery, self.policy = recovery, policy
        self.agent_type = agent_type
        self.grant_key = agent_type + "_regeneration"

    @staticmethod
    def operation_grant(data, operation):
        return next((data[k] for k in ("review_regeneration", "analysis_regeneration")
                     if data.get(k, {}).get("operation_id") == operation), {})

    def check(self, data):
        from harness.orchestrator.medical_recovery import configuration
        if data["config_fingerprint"] != configuration(self.recovery.workflow):
            raise ControlDenied("REGEN_CONFIG_MISMATCH")
        if not self.policy or datetime.fromisoformat(self.policy["valid_until"]) <= datetime.now(timezone.utc):
            raise ControlDenied("REGEN_PRICE_UNAVAILABLE")
        if data.get("model_budget", {}).get("blocked"):
            raise ControlDenied("REGEN_USAGE_EXCEEDS_RESERVATION")
        if any(o["state"] in {"reserved", "uncertain"} for o in data["operations"].values()):
            raise RecoveryError("UNCERTAIN")

    def quote(self, request):
        p = self.policy
        if request["provider"] != p["provider"] or request["model"] != p["model"]:
            raise ControlDenied("REGEN_MODEL_MISMATCH")
        # Whole request including original task and error feedback. This is a
        # versioned conservative estimate, not a provider-tokenizer guarantee.
        payload_bytes = len(json.dumps(request, ensure_ascii=False).encode())
        messages = request["args"][0]
        size = (payload_bytes * 5 + 3) // 4 + 4096 + 64 * len(messages)
        output = request["kwargs"].get("max_tokens")
        if size > p["max_input_tokens"] or type(output) is not int or not 0 < output <= p["max_output_tokens"]:
            raise ControlDenied("REGEN_TOKEN_BUDGET")
        # Reserve the configured input ceiling, never just the estimated size.
        return p["max_input_tokens"], output, p["max_input_tokens"] * p["input_nusd"] + output * p["output_nusd"]

    async def allocate(self, agent):
        result = []
        def change(data):
            self.check(data)
            seq = data.setdefault("model_sequences", {})
            old = max([o.get("generation", 0) for o in data["operations"].values()
                       if o["agent"] == agent and o["kind"] == "model"] + [seq.get(agent, 0)])
            seq[agent] = old + 1
            result[:] = [old + 1]
        await self.recovery.mutate(change)
        return result[0]

    def reserve_money(self, data, operation_id, request, *, extra=False):
        size, output, amount = self.quote(request)
        money = data.setdefault("model_budget", dict(policy_hash=digest(self.policy), entries={}))
        if money["policy_hash"] != digest(self.policy) or operation_id in money["entries"]:
            raise ControlDenied("REGEN_BUDGET_CONFLICT")
        if (len(money["entries"]) >= self.policy["max_requests"] or
                sum(e["charged_nusd"] for e in money["entries"].values()) + amount > self.policy["workflow_nusd"] or
                extra and amount > self.policy["extra_nusd"]):
            raise ControlDenied("REGEN_COST_BUDGET")
        money["entries"][operation_id] = dict(input_ceiling=size, output_ceiling=output,
            reserved_nusd=amount, charged_nusd=amount, actual_nusd=None, usage_status="UNKNOWN",
            request_hash=digest(request), price=dict(self.policy))

    async def claim(self, parent, batch, request, evidence_hash, *, stage_id=None, evidence_bundle_id=None):
        result = []
        def change(data):
            self.check(data)
            if self.grant_key in data:
                raise ControlDenied("STRUCTURED_REGEN_EXHAUSTED")
            op = data["operations"].get(parent)
            if not op or op["agent"] != self.agent_type or op["state"] != "completed" or digest(op["result"]) != op["result_hash"]:
                raise ControlDenied("REGEN_PARENT_NOT_COMPLETED")
            seq = data.setdefault("model_sequences", {})
            generation = max([o["generation"] for o in data["operations"].values()
                              if o["agent"] == self.agent_type and o["kind"] == "model"] + [seq.get(self.agent_type, 0)]) + 1
            seq[self.agent_type] = generation
            operation = digest([self.recovery.workflow.workflow_id, self.agent_type, "model", generation])
            grant = dict(state="RESERVED", operation_id=operation, parent_operation_id=parent,
                workflow_id=self.recovery.workflow.workflow_id, agent=self.agent_type, batch_id=batch,
                generation=generation, config_fingerprint=data["config_fingerprint"],
                evidence_hash=evidence_hash, request_hash=digest(request), business_status="not_evaluated")
            if self.agent_type == "analysis":
                if stage_id != "ordinary" and stage_id != "synthesis" and stage_id != f"map:{batch}":
                    raise ControlDenied("INVALID_REGEN_STAGE")
                if not evidence_bundle_id:
                    raise ControlDenied("REGEN_EVIDENCE_CHANGED")
                grant.update(stage_id=stage_id, evidence_bundle_id=evidence_bundle_id)
            data[self.grant_key] = grant
            try:
                self.reserve_money(data, operation, request, extra=True)
            except ControlDenied as exc:
                grant.update(state="NOT_ADMITTED", error=str(exc))
            result[:] = [dict(grant)]
        await self.recovery.mutate(change)
        if result[0]["state"] == "NOT_ADMITTED":
            raise ControlDenied(result[0]["error"])
        return result[0]

    def reserve_call(self, data, operation, request):
        self.check(data)
        grant = self.operation_grant(data, operation)
        if grant.get("operation_id") == operation:
            if grant["state"] != "RESERVED" or grant["request_hash"] != digest(request):
                raise ControlDenied("REGEN_REQUEST_MISMATCH")
            if operation not in data.get("model_budget", {}).get("entries", {}):
                raise ControlDenied("REGEN_RESERVATION_MISSING")
        else:
            self.reserve_money(data, operation, request)

    def sent(self, data, operation):
        grant = self.operation_grant(data, operation)
        if grant.get("operation_id") == operation:
            if grant["state"] != "RESERVED":
                raise ControlDenied("STRUCTURED_REGEN_EXHAUSTED")
            grant["state"] = "SENT"

    def settle(self, data, operation, response):
        entry = data["model_budget"]["entries"][operation]
        i, o = response.input_tokens, response.output_tokens
        if type(i) is int and type(o) is int and (i > entry["input_ceiling"] or o > entry["output_ceiling"]):
            data["model_budget"]["blocked"] = "REGEN_USAGE_EXCEEDS_RESERVATION"
            cost = max(0, i) * self.policy["input_nusd"] + max(0, o) * self.policy["output_nusd"]
            entry.update(actual_nusd=cost, charged_nusd=max(entry["reserved_nusd"], cost),
                         usage_status="EXCEEDS_RESERVATION", input_tokens=i, output_tokens=o, released_nusd=0)
        elif type(i) is int and type(o) is int and 0 < i <= entry["input_ceiling"] and 0 < o <= entry["output_ceiling"]:
            cost = i * self.policy["input_nusd"] + o * self.policy["output_nusd"]
            entry.update(actual_nusd=cost, charged_nusd=cost, usage_status="PROVIDER_REPORTED",
                         input_tokens=i, output_tokens=o, released_nusd=entry["reserved_nusd"] - cost)
        else:
            entry.update(usage_status="UNKNOWN", input_tokens=i, output_tokens=o)
        grant = self.operation_grant(data, operation)
        if grant.get("operation_id") == operation:
            grant.update(state="COMPLETED", response_hash=digest(asdict(response)))

    async def finish(self, status, error=None):
        def change(data):
            if data.get("model_budget", {}).get("blocked"):
                raise ControlDenied("REGEN_USAGE_EXCEEDS_RESERVATION")
            grant = data[self.grant_key]
            if grant["state"] != "COMPLETED":
                raise ControlDenied("REGEN_NOT_COMPLETED")
            grant.update(business_status=status, business_error=error)
            if error:
                grant["state"] = "FAILED"
        await self.recovery.mutate(change)

    async def failed(self, exc):
        def change(data):
            grant = data.get(self.grant_key)
            if grant and grant["state"] not in {"FAILED", "NOT_ADMITTED"}:
                grant.update(state="NOT_ADMITTED" if getattr(exc, "not_sent", False) else "UNCERTAIN",
                             error="REGEN_NOT_SENT" if getattr(exc, "not_sent", False) else "REGEN_OUTCOME_UNKNOWN")
        await self.recovery.mutate(change)
