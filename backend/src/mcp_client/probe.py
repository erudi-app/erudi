"""The MCP client's check of ``backend --bashkit-probe`` (#543).

Registered in ``src.core.bashkit_probe.EXTRA_CHECKS`` when imported, as the shell's own
(``src.shell.probe``). Everything it needs is imported in functions, which a frozen build can
lose without failing its start: a tool is converted, and the credential store of this system
imported. Libraries only: a module of the app would open its log in the data folder. Nothing is
connected to, and no secret is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.core.bashkit_probe import EXTRA_CHECKS


def _check(_root: Path) -> str:
    import jsonschema  # noqa: F401
    import mcp.client.auth  # noqa: F401
    import mcp.client.session  # noqa: F401
    import mcp.client.streamable_http  # noqa: F401
    from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
    from mcp.types import Tool

    if sys.platform == "darwin":
        from keyring.backends import macOS as store
    elif sys.platform == "win32":
        from keyring.backends import Windows as store
    else:
        import secretstorage  # noqa: F401
        from keyring.backends import SecretService as store

    tool = Tool(name="read", inputSchema={"type": "object", "properties": {}})
    nowhere = {"transport": "streamable_http", "url": ""}
    if convert_mcp_tool_to_langchain_tool(None, tool, connection=nowhere).name != "read":
        raise AssertionError("the tool was not converted")
    return f"tool converted, credential store {store.__name__}"


EXTRA_CHECKS.append(("mcp", _check))
