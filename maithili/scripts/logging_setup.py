"""
Shared logging setup for maithili data-collection scripts. Every script
should call get_logger("script_name") instead of using print() directly,
so run history accumulates in one persistent file across every script
instead of scattering across separate terminal sessions with nothing kept.

Writes to ../logs/maithili.log (append mode, shared across all scripts,
anchored to this file's location so it works from any cwd) and mirrors
everything to the terminal too.

Pass an explicit name (not __name__) so log lines are attributable --
every script runs as "__main__", so __name__ would be indistinguishable
in the shared file:
    from logging_setup import get_logger
    log = get_logger("import_archive")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "maithili.log")

_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _configured = True

    return logging.getLogger(name)
