"""Opt-in two-generation adapter; BaseAgent owns execution and conversation history."""
import copy
import os

from harness.core.context import LLMResponse
from harness.orchestrator.evidence import EvidenceError, canonical
from harness.tools.pubmed_evidence import PubMedEvidenceTool


def enabled():
    return os.environ.get("HARNESS_RESEARCH_TOOL_CALLING", "0") == "1"


def install(agent, binding, *, max_results=10, search_tool=None):
    if agent._tool_registry.list_tools():
        raise EvidenceError("TOOL_REGISTRY_NOT_EMPTY")
    if type(max_results) is not int or not 1 <= max_results <= 20:
        raise EvidenceError("INVALID_MAX_RESULTS")
    agent._research_tool_mode = True
    agent._research_tool_stats = dict(generations=0, model_tool_requests=0,
        tool_executions=0, tool_successes=0, tool_failures=0)
    agent._pubmed_binding = binding
    agent._tool_registry.register(BoundEvidenceTool(agent, max_results, search_tool))


async def persist(agent, error=None):
    if error is not None:
        agent._research_tool_error = error
    await agent._pubmed_binding["persist"]("research_tool_calling",
        {**agent._research_tool_stats, "error": getattr(agent, "_research_tool_error", None),
         "max_generations": 21 if agent._pubmed_binding.get("large_evidence") else 2, "max_tool_executions": 1,
         "tool_executions_definition": "entered evidence tool; schema/policy rejections excluded",
         "tool_failures_definition": "failed entered executions; interrupted executions may remain unresolved"})


async def begin_generation(agent):
    if agent._research_tool_stats["generations"] >= (21 if agent._pubmed_binding.get("large_evidence") else 2):
        raise EvidenceError("MODEL_CALL_LIMIT")
    agent._research_tool_stats["generations"] += 1
    await persist(agent)


async def record_response(agent, response):
    agent._research_tool_stats["model_tool_requests"] += len(response.tool_calls)
    await persist(agent)


class BoundEvidenceTool(PubMedEvidenceTool):
    def __init__(self, agent, max_results, search_tool):
        b = agent._pubmed_binding
        super().__init__(b["store"], tenant_id=b["tenant_id"], workflow_id=b["workflow_id"], search_tool=search_tool)
        self.agent = agent
        self.input_schema = copy.deepcopy(self.input_schema)
        # Target and original question are server-owned, not model arguments.
        self.input_schema["properties"].pop("target_papers", None)
        self.input_schema["properties"].pop("research_question", None)
        max_results_schema = self.input_schema["properties"]["max_results"]
        max_results_schema["maximum"] = max_results
        max_results_schema["default"] = max_results
        if b.get("large_evidence"):
            max_results_schema["minimum"] = max_results
        self.maximum = max_results

    async def execute(self, ctx, args):
        s = self.agent._research_tool_stats
        if s["tool_executions"]:
            raise EvidenceError("DUPLICATE_RETRIEVAL")
        s["tool_executions"] += 1
        await persist(self.agent)
        try:
            effective = {**args, "max_results": self.maximum}
            if self.agent._pubmed_binding.get("target_papers") is not None:
                effective.update(target_papers=self.agent._pubmed_binding["target_papers"],
                    research_question=self.agent._pubmed_binding["research_question"])
            result = await super().execute(ctx, effective)
            if result.is_error:
                raise EvidenceError("PUBMED_RETRIEVAL_OR_STORAGE_FAILED")
            # The reference originates from save_bundle, never from a model message.
            await self.agent._pubmed_binding["publish"](result.data["evidence_reference"])
            await self.agent._pubmed_binding["persist"]("retrieval", result.metadata["paper_retrieval"])
        except Exception:
            s["tool_failures"] += 1
            await persist(self.agent, "PUBMED_TOOL_FAILED")
            raise EvidenceError("PUBMED_TOOL_FAILED") from None
        s["tool_successes"] += 1
        await persist(self.agent)
        return result


async def complete_tool_research(agent, ctx, messages):
    from harness.agents.pubmed_workflow import complete_evidence
    agent._pubmed_active = True
    b, s = agent._pubmed_binding, agent._research_tool_stats
    async def fail(code):
        await persist(agent, code)
        return LLMResponse(content=canonical({"error": code}))
    if ctx.tenant_id != b["tenant_id"] or ctx.metadata.get("workflow_id") != b["workflow_id"]:
        return await fail("PUBMED_CONTEXT_NOT_BOUND")
    if s["generations"] >= 2:
        return await fail("MODEL_CALL_LIMIT")
    if s["generations"] == 0:
        if len(canonical(messages).encode()) + 1024 > ctx.max_tokens - ctx.token_count:
            return await fail("PUBMED_TOKEN_BUDGET")
        await begin_generation(agent)
        try:
            response = await agent._llm_router.complete(messages=messages,
                system="You are the Research Agent. Call pubmed_evidence exactly once to retrieve evidence for the user question. Only query and max_results are allowed. Do not invent evidence or answer before retrieval.",
                tools=agent._tool_registry.to_anthropic_format(), max_tokens=512,
                tenant_id=ctx.tenant_id, skip_cache=True)
        except Exception:
            await persist(agent, "MODEL_REQUEST_FAILED")
            raise
        await record_response(agent, response)
        if len(response.tool_calls) != 1 or response.tool_calls[0].name != "pubmed_evidence":
            await persist(agent, "REQUIRED_TOOL_CALL_INVALID")
            response.content = canonical({"error": "REQUIRED_TOOL_CALL_INVALID"})
            response.tool_calls = []
        return response
    if not b["reference"]() or s["tool_successes"] != 1:
        return await fail("EVIDENCE_NOT_BOUND")
    # Native loop has already executed the tool and appended its result.
    response = await complete_evidence(agent, ctx, bound_only=True, tool_history=messages)
    import json
    await persist(agent, json.loads(response.content).get("error"))
    return response
