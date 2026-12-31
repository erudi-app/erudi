"""The route Clear All Data calls before it stops the backend, under ``/erudi/secrets``.

The keys are in the system's credential store (``src.core.secret_store``), out of the folders
it then deletes, and only the backend knows which are this data folder's.
"""

from fastapi import APIRouter

from src.core import secret_store
from src.core.logging import logger
from src.domains.mcp.store import hub

router = APIRouter(prefix="/secrets", tags=["secrets"])


@router.delete("/", status_code=204)
async def delete_every_secret() -> None:
    """Delete every key and token of this data folder. 409 when the credential
    store is locked or gone: nothing more was deleted, and it can be asked again.
    The MCP servers stop first, for good: a session still open could write its
    tokens again."""
    await hub.stop()
    await secret_store.delete_all()
    logger.info("Every secret of this data folder was deleted")
