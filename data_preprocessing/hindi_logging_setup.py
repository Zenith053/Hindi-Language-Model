"""
Shared logging setup for Hindi preprocessing scripts living in
data_preprocessing/ (moved here from hindi/scripts/, which keeps its own
copy for the collection scripts that still live there). Every script
should call get_logger("script_name") instead of using print() directly,
so run history accumulates in one persistent file across every script
instead of scattering across separate terminal sessions with nothing kept.

Writes to ../hindi/logs/hindi.log -- the *same* log file the collection
scripts already write to, so preprocessing history sits alongside
collection history for this language, not in a separate log -- and
mirrors everything to the terminal too.

Pass an explicit name (not __name__) so log lines are attributable --
every script runs as "__main__", so __name__ would be indistinguishable
in the shared file:
    from hindi_logging_setup import get_logger
    log = get_logger("preprocess_hindi")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "hindi", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "hindi.log")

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
