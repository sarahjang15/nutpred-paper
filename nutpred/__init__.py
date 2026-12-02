"""Predict calcium, dietary fiber and iron of branded foods from the nutrition panel and ingredient list."""
import logging
from datetime import datetime
from pathlib import Path

__version__ = "0.3.0"


def start_log(directory: Path, step: str) -> logging.Logger:
    """Log to the screen and to <directory>/logs/<step>_<YYYYMMDD_HHMMSS>.log."""
    log_dir = Path(directory) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{step}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger("nutpred")
