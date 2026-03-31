from __future__ import annotations

import logging
import os

_CONFIGURED = False
DEFAULT_LEVEL = "INFO"


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED  # noqa: PLW0603
    if not _CONFIGURED:
        level_name = os.environ.get("SWIFT_TEXT_SOLVER_LOG_LEVEL", DEFAULT_LEVEL).upper()
        level = getattr(logging, level_name, logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        _CONFIGURED = True
    return logging.getLogger(name)
