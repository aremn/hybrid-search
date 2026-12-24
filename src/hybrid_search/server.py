"""Search as MCP tools."""

from collections.abc import Collection
from threading import Lock

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from hybrid_search.models import Reranker
from hybrid_search.search import Mode, search
from hybrid_search.store import Store


class Found(BaseModel):
    document_id: str
    text: str


def create_server(
    store: Store, groups: Collection[str], mode: Mode, reranker: Reranker | None
) -> MCPServer:
    """The groups are fixed here. They are not a tool argument, so a model cannot widen them."""
    server = MCPServer("hybrid-search")
    lock = Lock()  # tools run in threads and share one database connection

    @server.tool()
    def search_documents(query: str, limit: int = 5) -> list[Found]:
        """Find the documents that match a question best. Returns one passage of each."""
        with lock:
            store.reconnect_if_lost()
            chunks = search(
                store, query, groups, limit=min(max(limit, 1), 20), mode=mode, reranker=reranker
            )
        return [Found(document_id=chunk.document_id, text=chunk.text) for chunk in chunks]

    @server.tool()
    def read_document(document_id: str) -> str:
        """Read a whole document by its id."""
        with lock:
            store.reconnect_if_lost()
            document = store.read(document_id, groups)
        if document is None:
            raise ToolError(f"No such document: {document_id}")
        return f"{document.title}\n\n{document.text}"

    return server
