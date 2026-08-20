"""
Shared logging setup for Nepali data-collection scripts. Every script
should call get_logger("script_name") instead of using print() directly,
so run history accumulates in one persistent file across every script
instead of scattering across separate terminal sessions with nothing kept.

Writes to ../logs/nepali.log (append mode, shared across all scripts,
anchored to this file's location so it works from any cwd) and mirrors
everything to the terminal too. Same convention as hindi/scripts/ and the
old maithili/scripts/logging_setup.py.

    from logging_setup import get_logger
    log = get_logger("import_indiccorp_nepali")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # anchor paths to this file, not the cwd
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "nepali.log")

_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured  # mutate the module-level flag so setup only runs once
    if not _configured:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # % logging format placeholders
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")  # appends to LOG_PATH by default
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()  # mirrors log records to stderr/terminal
        console_handler.setFormatter(formatter)

        root = logging.getLogger()  # root logger: handlers here apply to every named logger
        root.setLevel(logging.INFO)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _configured = True

    return logging.getLogger(name)  # named logger propagates up to the configured root
