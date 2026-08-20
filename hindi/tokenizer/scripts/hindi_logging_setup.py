"""
Shared logging setup for Hindi tokenizer scripts living in
hindi/tokenizer/script/ (own copy, same pattern as
data_preprocessing/hindi_logging_setup.py -- duplicated rather than
shared, this project's convention throughout).

Writes to ../../logs/hindi.log (hindi/logs/hindi.log) -- the *same* log
file every other Hindi script writes to -- and mirrors everything to the
terminal too.

    from hindi_logging_setup import get_logger
    log = get_logger("train_tokenizer_hindi")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "hindi.log")

_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured  # mutate module-level flag so handlers are only attached once
    if not _configured:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")  # appends to hindi.log across runs
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()  # mirrors log records to stderr/terminal
        console_handler.setFormatter(formatter)

        root = logging.getLogger()  # root logger: configuring it affects every named logger below it
        root.setLevel(logging.INFO)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _configured = True

    return logging.getLogger(name)  # named child logger propagates up to the configured root
