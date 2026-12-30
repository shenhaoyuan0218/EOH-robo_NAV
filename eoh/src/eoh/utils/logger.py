# Copyright (c) 2026 Fei Liu. MIT License.

import logging
import sys


def setup_logger(log_path: str, debug: bool = False) -> logging.Logger:
    logger = logging.getLogger("eoh")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger
