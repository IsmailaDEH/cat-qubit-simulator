"""Journalisation : console concise (stderr) et fichier JSON lines détaillé.

La sortie standard est réservée aux résultats (chemins, tableaux) : les messages
de progression vont sur stderr, au niveau WARNING par défaut.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = "catqubit"
_STD_ATTRS = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


class JsonLinesFormatter(logging.Formatter):
    """Une ligne JSON par événement : horodatage UTC, niveau, module, message, champs extra."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in vars(record).items():
            if k not in _STD_ATTRS:
                payload[k] = v if isinstance(v, (str, int, float, bool, type(None))) else repr(v)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_console(verbosity: int = 0, quiet: bool = False) -> None:
    """Console sur stderr : WARNING (défaut), INFO (-v), DEBUG (-vv), ERROR (-q)."""
    logger = logging.getLogger(ROOT)
    logger.setLevel(logging.DEBUG)
    for h in list(logger.handlers):
        if getattr(h, "_catqubit_console", False):
            logger.removeHandler(h)
    level = logging.ERROR if quiet else {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    h = logging.StreamHandler(sys.stderr)
    h.setLevel(level)
    h.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    h._catqubit_console = True  # type: ignore[attr-defined]
    logger.addHandler(h)
    logger.propagate = False


class FileLog:
    """Ajoute un fichier JSON lines (niveau DEBUG) pendant la durée d'un bloc ``with``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.handler: logging.Handler | None = None

    def __enter__(self) -> FileLog:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handler = logging.FileHandler(self.path, encoding="utf-8")
        self.handler.setLevel(logging.DEBUG)
        self.handler.setFormatter(JsonLinesFormatter())
        lg = logging.getLogger(ROOT)
        lg.setLevel(logging.DEBUG)
        lg.addHandler(self.handler)
        return self

    def __exit__(self, *exc: object) -> None:
        if self.handler is not None:
            logging.getLogger(ROOT).removeHandler(self.handler)
            self.handler.close()
