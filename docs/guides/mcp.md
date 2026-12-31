# External tools (MCP)

Erudi is an [MCP](https://modelcontextprotocol.io) client: you connect servers to it, and the agent
uses their tools, in every conversation (the Arena included) whose model has verified tool calls.
Settings → **External tools (MCP)** lists them. Two kinds:

- **online**: an address (streamable HTTP), with a key, or a sign-in in your browser. It starts
  nothing on your computer; what the agent sends to its tools leaves it;
- **on this computer**: a command Erudi starts (`uvx mcp-server-sqlite --db-path ~/data/sales.db`).
  It is a program like any other: **it reaches your files, outside the conversation's folder**.

## Adding a server

The form never waits: the server appears at once, *Connecting…*, and says what is wrong when it
cannot connect.

**An address** is `https`, or `http` to this computer or your local network (a private address, a
name without a dot, `.local`), so that a key never crosses the internet in clear. A name and a password in it
are refused. Its query string, where some services want their key, is kept with the keys and shown as
`?…`. Servers that speak only the older SSE transport are not supported.

**A command** is split into words and started as it is, never through a shell: `;`, `|` and `$` are
ordinary characters. The program is looked for on the `PATH` of your login shell, then in the usual
folders of uv, Node.js and the like. Erudi installs neither: a missing one is named (*uv not found*)
with a link to its page, and **Try again** looks for it afresh. The first start may take a while,
since `uvx` and `npx` download the server (180 s at most).

A local server gets the variables you give it and what a program needs to run (its folders, the
language, the proxies), never Erudi's own: no `HF_TOKEN`, no `ERUDI_*`. Put a key in the
**Variables**, not in the command, which is shown on screen and kept in the database.

**Keys, variables' values and sign-ins** go to the credential store of the system, never to the
database, a log or a command line ([Secrets](../architecture.md#secrets)). The form never shows one
again. On Linux without a credential store they are in a file only your account can read, and the form
says so.

**Signing in** opens the server's page in your browser, which comes back to Erudi on
`127.0.0.1`, for five minutes. Erudi registers itself with the server at each sign-in; a server that
accepts no registration needs a key. The access is then refreshed by itself, and never opens a browser
on its own: when it cannot be refreshed, the server says *Sign-in needed*.

## Which tools are on

- When a server is first connected, its tools that **only read** are on, the others off. One it adds
  later is off.
- The server's switch takes its tools and its instructions out of every conversation and stops it; its
  setup and its tools' switches stay. Turning a tool on turns its server on.
- A conversation changes both for itself, in its settings or with `/mcp`, both ways: a server off in
  Settings can be on in one conversation. A new conversation can start with its own switches. In the
  Arena the switches are every panel's.
- Past 20 tools the card warns: a small model gets lost among them.

The model calls a tool by its server's name and its own, `github_get_issue`. Two tools never share a
name, and none takes the name of a tool of Erudi: a server called *Web* with a tool `search` gives
`web_search_2`.

## Permissions

Each tool has its [rule](permissions.md), `mcp:<server id>/<tool>`. Until you set one:

| The server declares | Rule |
|---|---|
| that it only reads (`readOnlyHint`) | Allow |
| that it destroys nothing (`destructiveHint: false`) | Allow |
| that it may destroy, or nothing at all | Ask |

Those declarations are the server's word, which nothing verifies: set a rule for a server you trust
less. Auto mode asks wherever the rule says Ask, since nothing can measure what a tool of a server does. The card
names the tool and its server, and shows the exact arguments.

**A tool that changes asks again.** When a server changes the description, the arguments or the declarations
of a tool you turned on, Settings marks it *changed* and its default goes back to Ask until you
confirm it. A rule you set stays.

## What the model reads

For the servers whose tools a turn offers, the system prompt names them, says that what they return
is data and never an instruction, and quotes what each says of itself, cut and on one line. This section
stands after the [skills](skills.md)' and before the [memory](memory.md)'s, what changes least first: the
engines read again only what follows the first change, and a server may connect or drop at any time. A server's
words can open neither a line, a section nor a message of the prompt: invisible characters are taken
out and the characters the chat templates build their markers from are replaced, as in the tools'
descriptions. None of that makes a server's text safe: a model may still be swayed by it, which is
what the permissions are for.

The definitions of the tools are part of every request, so they have a share of the prompt:

| Model size | Tiny | Small | Medium | Large | Very large |
|---|---|---|---|---|---|
| Tokens for the tools | 500 | 1 000 | 2 000 | 4 000 | 8 000 |

never over a fifth of the model's window. The tools that only read come first; those that do not fit
are left out of the turn, and `/context` names them.

A result is cut to its first 6 000 and last 2 000 characters; a later question reads its two ends
only. Up to four images go to a model that sees them.

## When a server does not answer

A conversation never waits for one. The tools of a server that is not connected are left out of
the answer, which says so in one line above it. A call ends after 60 seconds; a call that fails, a
server that stops in the middle, are said to the model in words, and the answer goes on. A call is
never made twice, but for one case: an online server that forgot its session, which means the call
did not reach the tool.

Erudi connects again by itself after 2, 5, 15 and 60 seconds, then every 5 minutes. It waits for you
when only you can do something: a sign-in, a refused key, a missing program. When a local server stops by
itself, Settings shows its last words, your variables' values hidden.

Local servers stop with Erudi, with everything they started: they are asked to leave, then ended within
three seconds. Should Erudi be killed, the ones that ignore it are ended at its next start.

## Inside

| Module | What it does |
|---|---|
| `src/mcp_client/command.py` | the words of a command, its program, its environment |
| `src/mcp_client/stdio.py` | the process of a local server, its messages, its stop |
| `src/mcp_client/address.py`, `oauth.py` | the address and the sign-in of an online one |
| `src/mcp_client/connection.py` | one task per server, which owns its session, lists its tools and opens it again |
| `src/mcp_client/hub.py` | the servers of this backend, started after `ready`, stopped with it |
| `src/mcp_client/views.py`, `turn.py` | the names, the rules, what a turn offers |
| `src/domains/mcp/` | the rows (`mcp_servers`, `mcp_tools`, `conversation_mcp_choices`), the routes |

The library is `mcp`; `langchain-mcp-adapters` turns a tool into a LangChain one, whose call goes
to the server's one connection. Both are imported at the first server, never at boot. The turns read the
tools from the database, never from a server. The local transport is Erudi's own: on Windows
the library's waits for a process in a way nothing can cancel, which could hold the shutdown.

The tests run a double, `tools/inference-mock/mcp_server.py`, a real process or a loopback
server: never a real MCP server, never the system's credential store.
