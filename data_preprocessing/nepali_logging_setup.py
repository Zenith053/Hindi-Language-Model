"""
Shared logging setup for Nepali preprocessing scripts living in
data_preprocessing/ (same pattern as hindi_logging_setup.py and
nepali/scripts/logging_setup.py, duplicated rather than shared -- this
project's convention throughout, since Hindi and Nepali never share code).

Writes to ../nepali/logs/nepali.log -- the *same* log file the collection
scripts already write to -- and mirrors everything to the terminal too.

    from nepali_logging_setup import get_logger
    log = get_logger("preprocess_nepali")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "nepali", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "nepali.log")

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
