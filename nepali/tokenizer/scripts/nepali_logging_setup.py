"""
Shared logging setup for Nepali tokenizer scripts living in
nepali/tokenizer/scripts/ (own copy, same pattern as
data_preprocessing/nepali_logging_setup.py -- duplicated rather than
shared, this project's convention throughout).

Writes to ../../logs/nepali.log (nepali/logs/nepali.log) -- the *same*
log file every other Nepali script writes to -- and mirrors everything to
the terminal too.

    from nepali_logging_setup import get_logger
    log = get_logger("train_tokenizer_nepali")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "..", "logs")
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
