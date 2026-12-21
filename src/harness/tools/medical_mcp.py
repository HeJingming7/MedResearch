"""Trusted local MCP transport for B8.2, not a model-selectable server launcher."""
import json
import os
import sys
import asyncio
from datetime import datetime
from pathlib import Path

import jsonschema

from harness.core.context import ToolResult
from harness.core.errors import ToolError, FailureClass
from harness.orchestrator.evidence import EvidenceError
from harness.tools.mcp_client import MCPServerConfig, MCPToolAdapter
from harness.tools.pubmed import PubMedSearchTool
from harness.orchestrator.medical_call_controls import ControlDenied, ControlUncertain


def enabled():
    return os.environ.get("HARNESS_RESEARCH_MCP", "0") == "1"


def local_config():
    script = Path(__file__).with_name("medical_pubmed_server.py").resolve()
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if k in os.environ}
    env.update(PYTHONPATH=str(script.parents[2]), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS
    controls = ACTIVE_CONTROLS.get()
    if controls is not None:
        if not controls.redis_url:
            raise EvidenceError("MCP_CONTROL_CONNECTION_MISSING")
        # Trusted child environment only; never sent as tool arguments or logged.
        env["HARNESS_MEDICAL_CONTROL_CHILD"] = json.dumps(dict(redis_url=controls.redis_url,
            tenant=controls.tenant, workflow=controls.workflow, config=controls.config))
    return MCPServerConfig(name="medical-pubmed", transport="stdio",
        command=[str(Path(sys.executable).resolve()), "-B", str(script)], env=env,
        timeout=45, inherit_env=False)


_DOCUMENT = {"type": "object", "additionalProperties": False,
    "required": ["pmid", "doi", "title", "abstract", "authors", "journal", "publication_date",
                 "publication_types", "pubmed_url", "source", "retrieved_at"],
    "properties": {
        "pmid": {"type": "string", "pattern": "^[0-9]+$"},
        "title": {"type": "string", "minLength": 1}, "source": {"const": "pubmed"},
        "doi": {"type": ["string", "null"]}, "abstract": {"type": ["string", "null"]},
        "journal": {"type": ["string", "null"]}, "publication_date": {"type": ["string", "null"]},
        "authors": {"type": "array", "items": {"type": "string"}},
        "publication_types": {"type": "array", "items": {"type": "string"}},
        "pubmed_url": {"type": "string"}, "retrieved_at": {"type": "string"}}}
_RESULT = {"type": "object", "additionalProperties": False,
    "required": ["status", "records", "pmids", "missing_pmids"],
    "properties": {"status": {"enum": ["ok", "partial", "no_results"]},
        "records": {"type": "array", "maxItems": 20, "items": _DOCUMENT},
        "pmids": {"type": "array", "maxItems": 20, "uniqueItems": True,
                  "items": {"type": "string", "pattern": "^[0-9]+$"}},
        "missing_pmids": {"type": "array", "maxItems": 20, "uniqueItems": True,
                          "items": {"type": "string", "pattern": "^[0-9]+$"}},
        "content_type": {"const": "metadata_and_abstracts"},
        "request_count": {"type": "integer", "minimum": 0},
        "search_returned_count": {"type": "integer", "minimum": 0},
        "search_duplicate_count": {"type": "integer", "minimum": 0},
        "search_rounds": {"type": "array", "maxItems": 2, "items": {"type": "object"}},
        "expansion_reason": {"type": "string"},
        "elapsed_seconds": {"type": "number", "minimum": 0}}}


class MedicalMCPConnection:
    """Open/close in the Job task; tools may be called by its child Agent task.

    Only local_config is used in production. config injection is for trusted tests.
    Data is validated here and again by EvidenceStore in BoundEvidenceTool.
    """
    def __init__(self, persist, *, config=None):
        self.adapter = MCPToolAdapter(config or local_config())
        self.persist = persist
        self.tool = None
        self.closed = False
        self.state = dict(status="not_connected", discovered_tools=0, executions=0,
                          successes=0, failures=0, error=None, lifecycle=[])

    async def record(self):
        await self.persist("research_mcp", self.state)

    async def connect(self):
        try:
            tools = await self.adapter.connect()
            self.state["discovered_tools"] = len(tools)
            if (len(tools) != 1 or tools[0].name != PubMedSearchTool.name
                    or tools[0].input_schema != PubMedSearchTool.input_schema):
                raise EvidenceError("MCP_DISCOVERY_REJECTED")
            self.tool = tools[0]
            self.state.update(status="connected")
            self.state["lifecycle"].append("connected")
            await self.record()
        except BaseException as exc:
            self.state.update(status="connection_failed", error="MCP_CONNECT_OR_DISCOVERY_FAILED")
            await self.record()
            await self.close()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise EvidenceError("MCP_CONNECT_OR_DISCOVERY_FAILED") from None

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self.tool = None
        await self.adapter.disconnect()
        if self.adapter.cleanup_error:
            self.state.update(status="close_failed", error="MCP_CLEANUP_FAILED")
            await self.record()
            raise EvidenceError("MCP_CLEANUP_FAILED")
        self.state["lifecycle"].append("disconnected")
        self.state["status"] = "disconnected"
        await self.record()

    async def execute(self, ctx, args):
        code = "MCP_INVALID_RESPONSE"
        attempted = False
        try:
            if self.tool is None:
                raise EvidenceError("MCP_NOT_CONNECTED")
            if self.state["executions"]:
                raise EvidenceError("MCP_DUPLICATE_EXECUTION")
            jsonschema.validate(args, PubMedSearchTool.input_schema)
            self.state["executions"] += 1
            attempted = True
            await self.record()
            from harness.orchestrator.medical_recovery import ACTIVE_RECOVERY
            recovery = ACTIVE_RECOVERY.get()
            from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS
            controls = ACTIVE_CONTROLS.get()
            if controls is not None:
                if recovery is not None:
                    await recovery.check_operation("research", "mcp", 1)
                reserve = (lambda send: recovery.call("research", "mcp", 1, args, send)) if recovery else None
                async def controlled_tool():
                    response = await self.tool.execute(ctx, args)
                    states = await controls.http_outcome()
                    if any(s in {"admitted", "sending", "uncertain"} for s in states):
                        from harness.orchestrator.medical_call_controls import ControlUncertain
                        raise ControlUncertain("MCP_HTTP_OUTCOME_UNKNOWN")
                    return response
                result = await controls.execute("logical:mcp:pubmed", "mcp:1",
                    controlled_tool, reserve=reserve)
            elif recovery is None:
                result = await self.tool.execute(ctx, args)  # native MCPToolWrapper
            else:
                result = await recovery.call("research", "mcp", 1, args,
                    lambda: self.tool.execute(ctx, args))
            if result.is_error:
                raise EvidenceError("MCP_SERVICE_ERROR")
            if not isinstance(result.data, str) or len(result.data.encode()) > 1_000_000:
                raise EvidenceError("MCP_INVALID_RESPONSE")
            data = json.loads(result.data)
            jsonschema.validate(data, _RESULT)
            ids = [d["pmid"] for d in data["records"]]
            for document in data["records"]:
                datetime.fromisoformat(document["retrieved_at"])
            if (len(data["pmids"]) > args.get("max_results", 10) or len(ids) != len(set(ids))
                or set(ids) & set(data["missing_pmids"])
                or set(ids) | set(data["missing_pmids"]) != set(data["pmids"])
                or any(d["pubmed_url"] != f'https://pubmed.ncbi.nlm.nih.gov/{d["pmid"]}/' for d in data["records"])
                or data["status"] == "ok" and data["missing_pmids"]
                or data["status"] == "partial" and not data["missing_pmids"]
                or data["status"] == "no_results" and data["pmids"]):
                raise EvidenceError("MCP_INVALID_RESPONSE")
            self.state["successes"] += 1
            self.state["retrieval"] = {k: data[k] for k in ("pmids", "missing_pmids", "search_returned_count", "search_duplicate_count", "request_count", "search_rounds", "expansion_reason") if k in data}
            await self.record()
            return ToolResult(data=data)
        except (ControlDenied, ControlUncertain) as exc:
            self.state["failures"] += int(attempted)
            self.state["error"] = exc.code
            await self.record()
            raise
        except ToolError as exc:
            code = "MCP_TIMEOUT" if exc.failure_class == FailureClass.TOOL_TIMEOUT else "MCP_TRANSPORT_FAILED"
        except EvidenceError as exc:
            code = str(exc)
        except Exception:
            pass
        if attempted:
            self.state["failures"] += 1
        self.state["error"] = code
        await self.record()
        return ToolResult(data=None, error=code)
