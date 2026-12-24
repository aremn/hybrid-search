import asyncio

from conftest import EVERYONE, document
from mcp import Client

from hybrid_search.search import Mode
from hybrid_search.server import create_server


def ask(store, *calls):
    """Call the tools at the same time over the MCP protocol."""

    async def run():
        async with Client(create_server(store, EVERYONE, Mode.HYBRID, None)) as client:
            return await asyncio.gather(*(client.call_tool(name, args) for name, args in calls))

    return asyncio.run(run())


def test_tools_search_and_read(store):
    store.put([document("a", "car price", title="Cars"), document("b", "storm")])
    found, text = ask(
        store,
        ("search_documents", {"query": "vehicle", "limit": 1}),
        ("read_document", {"document_id": "a"}),
    )
    assert found.structured_content == {"result": [{"document_id": "a", "text": "Cars\ncar price"}]}
    assert text.content[0].text == "Cars\n\ncar price"


def test_a_model_cannot_reach_other_groups(store):
    store.put([document("secret", "car price", {"board"})])
    found, text, widened = ask(
        store,
        ("search_documents", {"query": "car"}),
        ("read_document", {"document_id": "secret"}),
        ("search_documents", {"query": "car", "groups": ["board"]}),
    )
    assert found.structured_content == {"result": []}
    assert text.is_error
    assert widened.is_error or widened.structured_content == {"result": []}


def test_parallel_calls_share_the_connection(store):
    store.put([document(str(i), f"car {i}") for i in range(20)])
    results = ask(store, *[("search_documents", {"query": f"car {i}"}) for i in range(20)])
    assert all(len(result.structured_content["result"]) == 5 for result in results)
