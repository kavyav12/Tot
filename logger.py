import logging
import os
from datetime import datetime


def setup_logger():

    # Create logs directory
    os.makedirs("logs", exist_ok=True)

    # Create unique log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"logs/tot_run_{timestamp}.log"

    # Create ToT logger
    logger = logging.getLogger("ToT")
    logger.setLevel(logging.INFO)

    # Prevent duplicate handlers
    logger.handlers.clear()

    # ------------------------------------------------------------
    # FILE HANDLER
    # ------------------------------------------------------------

    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8"
    )

    # ------------------------------------------------------------
    # CONSOLE HANDLER
    # ------------------------------------------------------------

    console_handler = logging.StreamHandler()

    # Simple format
    formatter = logging.Formatter(
        "%(asctime)s | %(message)s",
        datefmt="%H:%M:%S"
    )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # ------------------------------------------------------------
    # START MESSAGE
    # ------------------------------------------------------------

    logger.info("=" * 60)
    logger.info("TREE OF THOUGHTS EXECUTION STARTED")
    logger.info("=" * 60)

    return logger