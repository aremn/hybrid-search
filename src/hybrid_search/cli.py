import argparse
import os
import stat
import sys
from contextlib import closing
from pathlib import Path

from hybrid_search.models import LocalEmbedder, LocalReranker
from hybrid_search.search import Mode, search
from hybrid_search.server import create_server
from hybrid_search.store import Document, Store, validate_source


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybrid-search")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser(
        "index", help="make the index match the .md and .txt files of a folder"
    )
    index.add_argument("folder", type=Path)
    index.add_argument("--source", help="prefix of the document ids, the folder's name by default")
    find = commands.add_parser("search", help="search once")
    find.add_argument("query")
    serve = commands.add_parser("serve", help="serve search as MCP tools over HTTP")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=9100)
    for command in (index, find, serve):
        command.add_argument("--group", action="append", required=True, dest="groups")
    for command in (find, serve):
        command.add_argument("--mode", type=Mode, choices=list(Mode), default=Mode.HYBRID)
    args = parser.parse_args()

    url = os.getenv("DATABASE_URL", "")
    if not url.strip():
        sys.exit("Set DATABASE_URL to the PostgreSQL connection string.")

    if args.command == "index":
        # Not resolve(): a link to the current release keeps its own name when it moves to the next.
        source = args.source
        if source is None:
            source = os.path.basename(os.path.abspath(args.folder))
        try:
            validate_source(source)
        except ValueError as error:
            sys.exit(str(error))
        try:
            folder = args.folder.resolve()  # one release even if the link moves meanwhile
            documents = [read(path, folder, args.groups) for path in text_files(folder)]
        except (OSError, UnicodeDecodeError) as error:
            sys.exit(f"The index was not changed: {error}")
        if not documents:
            # A wrong path or an unmounted disk must not empty the index.
            sys.exit(f"No .md or .txt files in {args.folder}")

    with closing(Store(url, None)) as store:
        if args.command == "index" or args.mode != Mode.WORDS:
            store.embedder = LocalEmbedder()
        if args.command == "index":
            embedded, deleted = store.sync(source, documents)
            print(f"{len(documents)} documents, {embedded} new or changed, {deleted} deleted")
            return

        reranker = LocalReranker() if args.mode == Mode.RERANKED else None
        if args.command == "search":
            sys.stdout.reconfigure(encoding="utf-8")
            for chunk in search(store, args.query, args.groups, mode=args.mode, reranker=reranker):
                print(f"{chunk.document_id}\n    {' '.join(chunk.text.split())}")
        else:
            server = create_server(store, args.groups, args.mode, reranker)
            server.run("streamable-http", host=args.host, port=args.port)


def text_files(folder: Path) -> list[Path]:
    def stop(error: OSError) -> None:
        # Skipped, the files of an unreadable folder would be deleted from the index.
        raise error

    root = folder.resolve()
    return sorted(
        path
        for parent, _, names in folder.walk(on_error=stop)
        for path in (parent / name for name in names)
        if path.suffix.lower() in {".md", ".txt"}
        and _is_file(path)
        # A link must not bring in a document that other groups own.
        and path.resolve().is_relative_to(root)
    )


def _is_file(path: Path) -> bool:
    """Raises if it cannot tell. Path.is_file() of Python 3.14 says False then."""
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:  # a link to nothing
        return False


def read(path: Path, folder: Path, groups: list[str]) -> Document:
    text = path.read_text(encoding="utf-8")
    return Document(path.relative_to(folder).as_posix(), path.stem, text, frozenset(groups))
