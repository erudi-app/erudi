"""The MCP client (#543): servers the user connects, and their tools in a turn.

* ``command``: the command line of a local server, its program, its environment;
* ``stdio``: the process of a local server and the messages it exchanges;
* ``oauth``: the sign-in of an online server;
* ``answers``: the size of what an online server answers;
* ``session``: the library's session, with what Erudi needs of it;
* ``definitions``: what is kept of a server's words and schemas;
* ``connection``: one owner per server, which opens and ends its session;
* ``hub``: the servers of this backend;
* ``turn``: what a turn offers of them.

The ``mcp`` and ``langchain_mcp_adapters`` packages are imported in functions: an
install without a server never loads them. This package is not called ``mcp``: the
library is.
"""
