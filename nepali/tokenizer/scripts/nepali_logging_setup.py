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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # absolute dir of this script, cwd-independent
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "..", "logs")  # os.path.join with ".." walks up dirs
os.makedirs(LOG_DIR, exist_ok=True)  # exist_ok=True: no error if dir already exists
LOG_PATH = os.path.join(LOG_DIR, "nepali.log")

_configured = False  # module-level flag, guards one-time handler setup across get_logger calls


def get_logger(name: str) -> logging.Logger:
    global _configured  # mutates the module-level flag defined above
    if not _configured:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")  # writes log records to nepali.log
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()  # mirrors log records to stderr/terminal
        console_handler.setFormatter(formatter)

        root = logging.getLogger()  # root logger: handlers attached here apply to all named loggers
        root.setLevel(logging.INFO)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _configured = True

    return logging.getLogger(name)
