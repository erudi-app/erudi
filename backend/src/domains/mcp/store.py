"""Where the MCP hub reads the servers and records what they list (``hub.ServerStore``):
the database, with a session per call, and the credential store."""

from __future__ import annotations

import json
from typing import Optional

from fastapi.concurrency import run_in_threadpool

from src.core import secret_store
from src.domains.mcp.repository import McpRepository
from src.domains.user_settings.repository import User_Settings_Repository
from src.mcp_client.connection import ServerConfig, config_secret
from src.mcp_client.hub import Hub


class DbServerStore:
    def _run(self, work):
        # Read here: ``init_database`` binds the factory after this module is imported.
        from src.database.core import SessionLocal

        db = SessionLocal()
        try:
            result = work(McpRepository(db))
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def wanted(self) -> set:
        return await run_in_threadpool(self._run, McpRepository.wanted)

    async def config(self, server_id: int) -> Optional[ServerConfig]:
        def read(repo: McpRepository):
            row = next((row for row in repo.servers() if row.id == server_id), None)
            if row is None:
                return None
            settings = User_Settings_Repository(repo.db).get()
            holds_secrets = row.has_key or row.has_query or bool(row.env_names)
            return holds_secrets, {
                "id": row.id,
                "name": row.name,
                "kind": row.kind,
                "url": row.url,
                "command": row.command,
                "language": settings.language if settings is not None else "en",
            }

        found = await run_in_threadpool(self._run, read)
        if found is None:
            return None
        holds_secrets, fields = found
        address = fields["url"] or fields["command"]
        secrets = await read_secrets(server_id, address) if holds_secrets else {}
        return ServerConfig(
            **fields,
            key=secrets.get("key"),
            query=secrets.get("query"),
            env=secrets.get("env", {}),
        )

    async def save_listing(self, server_id: int, instructions: Optional[str], tools: list) -> None:
        await run_in_threadpool(
            self._run, lambda repo: repo.save_listing(server_id, instructions, tools)
        )


async def read_secrets(server_id: int, address: str) -> dict:
    """``{"key", "query", "env"}``, each only when there is one. ``address`` is the server's, or
    its command: secrets written for another one are not its own, whatever left them there."""
    raw = await secret_store.get(config_secret(server_id))
    secrets = json.loads(raw) if raw else {}
    return secrets if secrets.pop("address", None) == address else {}


async def write_secrets(server_id: int, address: str, secrets: dict) -> None:
    kept = {name: value for name, value in secrets.items() if value}
    if kept:
        kept["address"] = address
        await secret_store.set(config_secret(server_id), json.dumps(kept))
    else:
        await secret_store.delete(config_secret(server_id))


#: The servers of this backend: started and stopped by the lifespan.
hub = Hub(DbServerStore())
