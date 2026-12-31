<!--
  Generated from backend/tests/quality/coverage.json; do not edit by hand.
  Regenerate: python scripts/dev/contract_snapshots.py capabilities-doc
-->

# Chat capabilities

The chat capabilities of each release, their state, the pull request that
activates each one and the end-to-end scenarios that prove it. The source is
`backend/tests/quality/coverage.json`; this page is generated from it.

A capability is `planned` until the pull request that activates it lands with
its scenarios. It is then `active` and declared in `APP_CAPABILITIES`
(`backend/src/core/capabilities.py`); an `active` capability has at least one
scenario. How to change the plan: [Contracts and registries](contracts.md).

| Capability | What it does | Release | Status | Activated by | Scenarios |
|---|---|---|---|---|---|
| `edit_message` | Edit any message after the last compaction, a slipped-in one included: it and everything after it leave the conversation and the model's memory, and the conversation goes on from the edited message. | 1.5.0 | active | PR-5 | CH-E1, CH-E2, CH-E3, CH-E4, CH-E5, CH-Z1 |
| `regenerate_any_answer` | Regenerate any answer after the last compaction, not only the last one: everything after its message leaves, and the message is sent again word for word. | 1.5.0 | active | PR-5 | CH-R1, CH-R2, CH-R3, CH-Z1 |
| `take_back_last` | Take back the last exchange: the last message and everything after it leave the screen and the model's memory, and the message returns to the input with its images and documents. | 1.5.0 | active | PR-3, PR-5 | CH-T1, CH-T2, CH-T3 |
| `tool_result_memory` | Web and knowledge-base search results stay in the model's context until a compaction absorbs them; only the technical details of the calls leave. | 1.5.0 | active | PR-4 | CH-W1, CH-W2 |
| `mid_turn_insert` | A message sent while an answer is being written slips into the turn at the next tool boundary, as a message of its own. | 1.5.0 | active | PR-7 | CH-M1, CH-M2, CH-M3, CH-M4, CH-M5, CH-M6 |
| `image_memory` | Images are counted at their real cost and stay in the context until a summary absorbs them. | 1.5.0 | active | PR-IMG-2 | CH-I1, CH-I2, CH-I3, CH-I4 |
| `tool_permissions` | Decide what the agent's tools may do: three modes (Ask, Auto, Never ask) and a rule per tool (Allow, Ask, Refuse), global and per conversation; a call the rules ask about pauses the answer on an approval card (allow once, in this conversation, always, or refuse with a reason), Stop and the gestures that change the conversation refuse it, and a card left waiting at a quit comes back as an interrupted request. | 1.6.0 | active | PR-12 | CH-P1, CH-P2, CH-P3, CH-P4, CH-P5, CH-P6 |
| `shell` | The agent works on files with a shell: in a conversation, a model that can use tools runs bash commands in the conversation's own work folder (created at its first file, opened from the conversation, sent to the Trash with it) or in the folder of the computer the user chose for it (checked by the backend, never created, never deleted, said missing while it is not there); every command runs first on a copy of the folder and only its measured effects are applied, so creating runs, and moving or renaming the user's files, deleting or overwriting asks with a card that says what moves and what goes to the Trash; Stop never applies a command's effects. The files and images attached to the conversation are copied into its work folder, read-only, and the agent reads them again at any time, after a summary too: the text of a PDF, Word or Excel file, and an image for a model that sees them. | 1.6.0 | active | PR-14a, PR-14b, PR-14c | CH-S1, CH-S2, CH-S3, CH-S4, CH-S5, CH-S9, CH-S10, CH-S11, CH-S12, CH-S13, CH-S14, CH-S16, CH-S17 |
| `model_recommendations` | The Models page recommends the strongest models that fit this computer, from the catalog's ranking: a league of duels on the benchmarks the official cards of the retained families publish, read when the catalog is built. | 1.6.0 | active | PR-8, PR-11 | CH-C1, CH-C2 |
| `agent_memory` | The agent keeps memories as files the user can read, correct and delete: what it remembers for every conversation, which asks with a card by default, and each conversation's own notes. The model reads their titles with every question and a detail when it needs it; an ephemeral conversation and the Arena have none. | 1.6.0 | active | PR-15 | CH-K1, CH-K2, CH-K3, CH-K4, CH-K5, CH-K6 |
| `cloud_models` | Models of a cloud provider the user adds, over an OpenAI- or Anthropic-compatible API: its key stays in the system's credential store, its models join the picker, and a conversation on one takes nothing of this computer's engine and says that it leaves the computer. | 1.6.0 | active | PR-18 | CH-V1, CH-V2, CH-V3, CH-V4, CH-V5, CH-V6, CH-V7 |
| `mcp` | The user connects MCP servers, online or local, and the agent uses their tools: each server and tool has its switch, a conversation changes them for itself, a call follows the permissions, the keys stay in the system's credential store, and a server that is slow or stopped never holds a conversation. | 1.6.0 | active | PR-17 | CH-M1, CH-M2, CH-M3, CH-M4, CH-M5, CH-M6 |
| `model_update` | An installed model updates to its newer release in one step: the new one is downloaded and checked, the conversations and the assistants move to it, and the old one is deleted unless the user keeps it. | 1.6.0 | active | PR-11 | CH-C3, CH-C4 |
| `agent_skills` | Skills in the Agent Skills format, as folders the user can read and change: the model reads the names and descriptions of the ones switched on with every question, in every conversation, and a method when a task calls for it; a message that starts with a skill's name forces it. They are imported from a folder or a zip, or written by the agent and installed on a card that always asks; one is built in. | 1.6.0 | active | PR-16 | CH-SK1, CH-SK2, CH-SK3, CH-SK4, CH-SK5 |
