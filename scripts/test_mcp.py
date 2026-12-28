import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    params = StdioServerParameters(command="uv", args=["run", "python", "-m", "brandads.mcp_server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            for name, args in [
                ("get_brand_profile", {"brand_id": "starbucks"}),
                ("search_passages", {"brand_id": "starbucks", "query": "holiday treats", "k": 2}),
                ("get_product", {"brand_id": "starbucks", "product": "Merry Berry"}),
            ]:
                result = await session.call_tool(name, args)
                print(f"\n=== {name}({args})")
                print(json.dumps(json.loads(result.content[0].text), indent=2)[:600])


asyncio.run(main())