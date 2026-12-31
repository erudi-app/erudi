# Cloud providers

Erudi runs models on your computer. It can also talk to models that run elsewhere: you add a
**provider**, a service or a server that speaks one of two APIs, and its models join the model
picker beside your own.

**What you send to one of these models leaves your computer.** The Providers card says it before you
add anything, a line at the top of the conversation says it as long as the conversation is on such a
model, and a small cloud marks it in Recents. [What leaves your computer](../privacy.md) lists every
request.

## Adding one

**Settings → Cloud providers → Add a provider**:

- **the type of API**: *OpenAI compatible* (OpenAI, Mistral, OpenRouter, Groq, DeepSeek, Ollama,
  LM Studio, vLLM...) or *Anthropic compatible* (Anthropic, and the services that offer such an
  address). Nothing in Erudi is specific to one service: a provider is a name, a type and an address;
- **the base URL**, version included for an OpenAI-compatible one (`https://api.openai.com/v1`),
  without it for Anthropic (`https://api.anthropic.com`; a `/v1` typed there is taken off);
- **the API key**, or nothing for a server without keys.

**Test the connection** tries what is typed and saves nothing. A provider that does not answer can be
saved all the same (a server at home that is off); one that refuses the key cannot.

| Accepted | Refused |
|---|---|
| `https` anywhere | `http` to a name or an address of the internet: the key would travel in clear |
| `http` to this computer, a private address, a one-word or a `.local`, `.lan`, `.internal`, `.home.arpa`, `.ts.net` name (Tailscale, `100.64.0.0/10` included) | an address with a user name, a password, a `?` or a `#` |
| | link-local addresses (`169.254.x.x`, `fe80::`), `metadata.google.internal` and `fd00:ec2::254`, where cloud machines hand out their credentials |

Amazon Bedrock and Google Vertex AI are not supported: both sign their requests their own way.

### The key

It is kept in the credential store of your system: the Keychain on macOS, the Credential Manager on
Windows, the Secret Service on Linux (GNOME Keyring, KWallet, KeePassXC). On a Linux without one, it
is kept in a file of Erudi's data folder that only your account can read, and the form says so. The
database knows only the *name* of the entry ([Secrets](../architecture.md#secrets)).

- It is read the first time a message needs it, not at start, and not to show the picker.
- It is never logged, never on a command line, and the app never shows more than its two ends.
- It belongs to the server it was given for. Changing the address to another scheme, host or port
  asks for the key again; changing the path does not.
- It is sent to that server only: a redirection is never followed, and no variable of your
  environment (`OPENAI_CUSTOM_HEADERS`, `ANTHROPIC_AUTH_TOKEN`...) replaces it or goes with it.
- A proxy set in your environment is used for an address of the internet only, through a tunnel it
  cannot read. What is on this computer or your network is reached directly.
- It is deleted with its provider, and by Clear All Data.

## Its models

The list is read at the provider (`GET /v1/models`, every page) when you add it and on **Refresh the
list**. Models that are not made for chat (embeddings, speech, images) are left out. The **five most
recent** are on at first; a provider that was off then gets its list, and those five, at the first
**Refresh the list** that it answers. The switch of each one says whether the picker shows it. Turning one off
never touches a conversation or an assistant that uses it. A model the provider stops listing leaves
the table, and its conversations ask for another one. **An assistant whose model or provider is gone**
is what it is when a local base model is deleted: it keeps its documents and its conversations, cannot
answer, and **Re-bind** on the Models page gives it another model, local or cloud.

**A model the list does not have** is added by its identifier, at the bottom of the table. So is every
model of a provider that has no list.

**The context window** is the provider's when it gives one. Most OpenAI-compatible services do not:
Erudi assumes 128,000 tokens and says "assumed". Click the figure to set the real one, above all for
a server of yours: **Ollama cuts what goes past its own window without a word** (4,096 tokens unless
its `OLLAMA_CONTEXT_LENGTH` says otherwise). When a provider refuses a message for being too long and
names its limit, Erudi keeps that limit, and the next message is summarized to fit.

**What a refusal teaches** (this model reads no image, calls no tool) is kept with the model.
**Refresh the list** forgets it, should it be wrong, and leaves what the list itself says.

## In a conversation

The picker has one heading per place: this computer, then each provider. Opening it asks each
provider whether it answers, without sending the key; one that does not is greyed.

Everything works as with a local model: the [shell](shell.md), the
[permissions](permissions.md), attachments, web search, compaction, taking back, editing and
regenerating. A conversation can go from a local model to a cloud one and back, or from one provider
to another; its history follows it. What differs:

- **It takes nothing of this computer's engine.** No model is loaded or unloaded for it, and it
  answers while a local model answers another conversation. In the [Arena](conversations.md#the-arena),
  a cloud panel starts at once, beside anything.
- **Titles and summaries** are written by the same cloud model. The title is asked for as soon as your
  first message is written, and nothing waits for it: neither the answer, nor your next message.
- **The whole conversation goes.** One that began on a local model takes with it what the agent had
  read there: excerpts, files, memories, results of tools.
- **The global [memory](memory.md) is not used**, unless **Use the global memory with cloud models** is
  on in Settings → Memory. The conversation's own notes are, and go to its provider.
- **A [knowledge-base](knowledge_base.md) assistant** can be made on a cloud model, and an orphaned one
  bound to it. Its documents are indexed and searched on this computer; the excerpts found for a
  question go to the provider with it. A model that calls tools searches by itself, another one
  receives the excerpts beside the question.
- **Creativity and diversity** are sent only once you move them; until then the provider's own
  defaults apply. An Anthropic-compatible provider takes neither: version `2026-10-21` of that API, the one
  Erudi speaks, refuses them on every model.
- **Effort** Medium sends nothing. The other levels go to the provider in its own terms; None is
  the lowest level on an Anthropic model, whose recent versions always reason. When the model does
  not offer the level you chose, a line under the answer says that another one was used.
- **[External tools](mcp.md)** and **[skills](skills.md)** work as with a local model. The names and
  descriptions of those switched on go to the provider with each message, then the results of a tool
  and the text of a skill the agent reads.
- **Images** go as [the same reduced copies](conversations.md#what-the-model-reads-of-an-image). A
  model that refuses them is remembered, and the next messages go without.

Erudi shows tokens, never prices.

### When it fails

The answer says what happened and what to do, with the provider's own sentence under Details: the key
is refused or cannot be read, the account has no credit left, too many requests, the provider is
overloaded or cannot be reached, the model is gone, an image is too large or of a format it does not
take, the address does not serve this type of API. An answer the provider cut (its connection, its
longest answer, its safety system) keeps its text, and a line under it says why it stops. The model
reads that text on the next message, and that it was cut: "go on" continues it. A request that got no answer yet is tried again
twice, waiting as long as the provider asks; nothing is sent again once text has appeared. A provider
that stays silent for ten minutes ends the answer. **Stop** closes the connection at once; what the
provider had already written may be billed.

## How it is built

| Module | What it holds |
|---|---|
| `src/entities/Provider.py`, `Llm` | a provider; a cloud model is an `llms` row with `local = 3`, `provider_id`, `provider_model`, `in_picker`, its facts in `generation_hints`; an assistant made from it is a row of its own with the same `provider_id` and `provider_model` |
| `src/cloud/address.py` | the addresses accepted, and what each one reaches |
| `src/cloud/http.py` | the HTTP clients: no redirect, a fixed list of headers (nothing of the `OPENAI_*` or `ANTHROPIC_*` variables of your environment leaves) |
| `src/cloud/listing.py` | the list of models and what it says of each |
| `src/cloud/keys.py` | the keys, over `src/core/secret_store.py` |
| `src/cloud/failures.py` | any error of a provider as a `CloudCallException` with a `kind`, without the key |
| `src/cloud/reachability.py` | whether a provider answers |
| `src/domains/providers/` | the routes, under `/erudi/providers` |
| `src/agents/turn_target.py` | where a turn runs, decided once from the model's row |
| `src/agents/cloud_model.py` | one LangChain client per protocol |
| `src/agents/openai_responses.py` | the answers of the Responses API, and the encrypted reasoning it wants back |

**The runner does not know what a cloud model is.** `turn_target(llm)` gives it the guard to hold (this
computer's generation lock, or nothing), the chat client and an engine to question. The cloud one
answers its window and nothing else, and every other probe of the runner is optional.

**Every message has one shape**, whatever wrote it: text, tool calls, reasoning. The Anthropic client
turns its events into it, which is why a conversation moves freely. Four rules follow from the
services:

- Anthropic's thinking blocks are signed over everything before them, and Erudi rewrites the history
  (summaries, messages taken back). They are never sent back.
- Some OpenAI-compatible services (DeepSeek) refuse a conversation with tools unless their
  `reasoning_content` comes back. It goes back to the provider that wrote it, and to no other.
- OpenAI's own chat completions refuse tools to a recent model that reasons. **OpenAI itself is asked
  through its Responses API**, with `store: false`: nothing is kept there for a later request. Which
  hosts are is data (`RESPONSES_HOSTS`, `src/cloud/model.py`: `api.openai.com` and those under it,
  such as `eu.api.openai.com`); every other one speaks chat completions. What the model thought comes back encrypted and is returned to that same model with the
  results of the tools it called, within the answer under way; it is dropped after it.
- Chat completions take no image in the result of a tool: the image follows, in a message of its own,
  as for a local model (`_ShownImagesMiddleware`).

Compatible services disagree on the optional fields of a request. When one refuses a field by name
(`stream_options`, `reasoning_effort`, `temperature`, `cache_control`...), the request goes again
without it. If that one is answered, that value of that field is left out for that model until the app
quits. A title teaches nothing: its request is unlike a conversation's.

**A provider is changed by one request at a time.** Changing it, refreshing its list and deleting it
each hold its lock from the read of its row to the last write (`_alone_on`,
`src/domains/providers/services.py`), so a key never ends beside an address it was not given for, nor
in the credential store without a provider.

The tests run both protocols, and the Responses API, against a strict double,
`tools/inference-mock/provider_mock_server.py`. It follows the public documentation: no test runs
against a real provider.
