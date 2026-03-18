"""
Logging configuration using loguru.
"""

import sys
from pathlib import Path

from loguru import logger


def setup_logger(
    log_dir: str = "experiments/logs",
    level: str = "INFO",
    rotation: str = "10 MB",
) -> None:
    """Configure the global logger.

    Args:
        log_dir: Directory to store log files.
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        rotation: Log file rotation policy.
    """
    # Remove default handler
    logger.remove()

    # Console handler
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    # File handler
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger.add(
        str(log_path / "run_{time}.log"),
        level="DEBUG",
        rotation=rotation,
        retention="30 days",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
            "{name}:{function}:{line} | {message}"
        ),
    )

    logger.info("Logger initialized")
