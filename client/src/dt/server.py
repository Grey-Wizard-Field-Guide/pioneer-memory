"""Exactly two on-demand tools over stdio, with no proactive messages."""
# mcp 2.2.0 renamed FastMCP to MCPServer. Keep the pinned SDK.
from mcp.server.mcpserver import MCPServer as FastMCP
from mcp.server.mcpserver.exceptions import ToolError

from . import _format, service

mcp = FastMCP("dt", log_level="ERROR")


@mcp.tool(structured_output=False)
def search(question: str, scope: str = "both", k: int = 10) -> str:
    """Search the memory by meaning. Returns the nearest hits as readable text.
    Runs only when called."""
    try:
        _format._search_args(scope, k)
        return _format.search(service.search(question, scope, k))
    except (service.ServiceError, ValueError) as exc:
        raise ToolError(f"search failed: {exc}") from exc


@mcp.tool(structured_output=False)
def express(session: str, budget: int = 3000, focus: str = "recent") -> str:
    """Render a session at a token budget. Returns the text as the service served it.
    Runs only when called."""
    try:
        _format._express_args(budget, focus)
        return _format.express(service.express(session, budget, focus))
    except (service.ServiceError, ValueError) as exc:
        raise ToolError(f"express failed: {exc}") from exc


# The pinned SDK installs these surfaces even when empty. It exposes no removal
# API; remove the defaults rather than advertising resources/prompts/subscriptions.
for _method in tuple(mcp._lowlevel_server._request_handlers):
    if _method.startswith(("resources/", "prompts/", "subscriptions/")):
        del mcp._lowlevel_server._request_handlers[_method]


def run() -> None:
    mcp.run(transport="stdio")
