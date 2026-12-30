"""The catalog seam: a published catalog served by a double on this computer.

``ERUDI_MOCK_CATALOG_URL`` replaces the address of the GitHub release ``catalog`` for the
background refresh (``src.database.catalog_refresh``), and with it the public keys the app
trusts: the double's catalogs are signed with a test key anyone can derive
(``backend/tests/_catalog_signer.py``), and a catalog signed for real is refused. The address
must be on this computer, so an armed run never asks GitHub for anything.
"""

from __future__ import annotations

import re
from typing import Optional

from src.core import catalog_trust
from src.core.build_flags import MOCK_CATALOG_URL
from src.core.exceptions import EngineException
from src.core.logging import logger
from src.seams import read_seam

TEST_PUBLIC_KEY = "sSn5PiCmCayp4jStjqkrYzDUB2zaG5guvp34dJIA98k="

_LOOPBACK = re.compile(r"http://127\.0\.0\.1:\d+(/[\w.-]+)*")


def arm_catalog_double() -> Optional[str]:
    """The double's address, once the test key is the only one trusted, or ``None``."""
    url = read_seam(MOCK_CATALOG_URL, warn=logger.warning)
    if url is None:
        return None
    if _LOOPBACK.fullmatch(url) is None:
        raise EngineException(message=f"{MOCK_CATALOG_URL} must be http://127.0.0.1:<port>/<path>")
    catalog_trust.CATALOG_PUBLIC_KEYS = (TEST_PUBLIC_KEY,)
    return url
