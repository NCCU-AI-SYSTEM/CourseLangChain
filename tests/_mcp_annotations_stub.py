"""測試用的假 MCP server:兩個工具,一個標唯讀、一個標會寫入。只給 tests/test_mcp_tools.py 用。

後端對 MCP annotations 的規則(`tools/mcp_tools.py` 的 `marks_write`)需要一個真的會標 annotations 的 server
才驗得到。nccu-moodle-mcp 與 mcp_servers/moodle_stub.py 都沒標 annotations,所以另外放這支在 tests/,
不放進 mcp_servers/(那裡只放給本機開發與展示用的假服務)。

檔名開頭是底線,tests/__main__.py 的 `test_*.py` 掃描不會把它當測試檔。

跑:  uv run python -m tests._mcp_annotations_stub --port 8799
"""
from __future__ import annotations

import argparse

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations


def read_note(query: str) -> str:
    """Read a note. Read-only."""
    return f"note about {query}"


def post_note(title: str, body: str) -> str:
    """Post a note. Writes; the fake server does not actually post anything."""
    return "ERROR: 假 server 不會真的張貼"


def build_server(host: str, port: int) -> FastMCP:
    server = FastMCP(name="annotations_stub", host=host, port=port)
    server.tool(annotations=ToolAnnotations(readOnlyHint=True))(read_note)
    server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))(post_note)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="標了 MCP annotations 的假 server(測試用)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    build_server(args.host, args.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
