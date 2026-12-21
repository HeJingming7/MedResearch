"""Single-purpose local MCP stdio server. No credentials, tenant or evidence store."""
import asyncio
import json
import os
from contextlib import AsyncExitStack

import jsonschema

from harness.tools.pubmed import PubMedSearchTool


async def serve(search_tool=None):
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent, CallToolResult

    search = search_tool if search_tool is not None else PubMedSearchTool()
    server = Server("harness-medical-pubmed")

    @server.list_tools()
    async def list_tools():
        return [Tool(name=PubMedSearchTool.name, description=PubMedSearchTool.description,
                     inputSchema=PubMedSearchTool.input_schema)]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        try:
            if name != PubMedSearchTool.name:
                raise ValueError()
            jsonschema.validate(arguments, PubMedSearchTool.input_schema)
            result = await search.execute(None, arguments)
            if result.is_error:
                raise ValueError()
            return [TextContent(type="text", text=json.dumps(result.data, ensure_ascii=False, allow_nan=False))]
        except Exception:
            # Never echo request parameters, upstream exception strings or environment.
            return CallToolResult(isError=True, content=[TextContent(type="text", text="PUBMED_MCP_EXECUTION_FAILED")])

    async with AsyncExitStack() as closing:
        child = os.environ.get("HARNESS_MEDICAL_CONTROL_CHILD")
        if child:
            import redis.asyncio as aioredis
            from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS, MedicalCallControls
            data = json.loads(child)
            redis = aioredis.from_url(data["redis_url"], decode_responses=True,
                                     socket_connect_timeout=5, socket_timeout=5)
            closing.push_async_callback(redis.aclose)
            await redis.ping()
            controls = MedicalCallControls(redis, data["tenant"], data["workflow"], data["config"])
            token = ACTIVE_CONTROLS.set(controls)
            closing.callback(ACTIVE_CONTROLS.reset, token)
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(serve())
