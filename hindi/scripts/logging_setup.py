"""
Shared logging setup for hindi data-collection scripts. Every script
should call get_logger("script_name") instead of using print() directly,
so run history accumulates in one persistent file across every script
instead of scattering across separate terminal sessions with nothing kept.

Writes to ../logs/hindi.log (append mode, shared across all scripts,
anchored to this file's location so it works from any cwd) and mirrors
everything to the terminal too.

Pass an explicit name (not __name__) so log lines are attributable --
every script runs as "__main__", so __name__ would be indistinguishable
in the shared file:
    from logging_setup import get_logger
    log = get_logger("hindi_scraper")
    log.info("...")
"""

import logging
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # anchor paths to this file, not cwd
LOG_DIR = os.path.join(SCRIPT_DIR, "..", "logs")  # ".." walks up a dir
os.makedirs(LOG_DIR, exist_ok=True)  # create dir tree, no error if it already exists
LOG_PATH = os.path.join(LOG_DIR, "hindi.log")

_configured = False  # module-level flag so handlers are only attached once


def get_logger(name: str) -> logging.Logger:
    global _configured  # mutate the module-level flag defined above
    if not _configured:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # logging % placeholders
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")  # appends by default
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()  # mirrors output to stderr/terminal
        console_handler.setFormatter(formatter)

        root = logging.getLogger()  # root logger: handlers here apply to all named loggers
        root.setLevel(logging.INFO)
        root.addHandler(file_handler)
        root.addHandler(console_handler)
        _configured = True

    return logging.getLogger(name)
