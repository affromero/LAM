# 
# Toyota Motor Europe NV/SA and its affiliated companies retain all intellectual 
# property and proprietary rights in and to this software and related documentation. 
# Any commercial use, reproduction, disclosure or distribution of this software and 
# related documentation without an express license agreement from Toyota Motor Europe NV/SA 
# is strictly prohibited.
#

# Modified to scope logging resources to a single tracking run.
# Based on VHAP (https://github.com/ShenhanQian/VHAP), CC BY-NC-SA 4.0.

import logging
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path


def _colored(msg: str, color: str) -> str:
    colors = {'red': '\033[91m', 'green': '\033[92m', 'yellow': '\033[93m', 'normal': '\033[0m'}
    return colors[color] + msg + colors["normal"]


class ColorFormatter(logging.Formatter):
    """
    Class to make command line log entries more appealing
    Inspired by https://github.com/facebookresearch/detectron2
    """

    def formatMessage(self, record: logging.LogRecord) -> str:
        """
        Print warnings yellow and errors red
        :param record:
        :return:
        """
        log = super().formatMessage(record)
        if record.levelno == logging.WARNING:
            prefix = _colored("WARNING", "yellow")
        elif record.levelno == logging.ERROR or record.levelno == logging.CRITICAL:
            prefix = _colored("ERROR", "red")
        else:
            return log
        return prefix + " " + log


def get_logger(
    name: str,
    level: int = logging.DEBUG,
    root: bool = False,
    log_dir: str | Path | None = None,
    *,
    resources: ExitStack | None = None,
) -> logging.Logger:
    """
    Replaces the standard library logging.getLogger call in order to make some configuration
    for all loggers.
    :param name: pass the __name__ variable
    :param level: the desired log level
    :param root: call only once in the program
    :param log_dir: if root is set to True, this defines the directory where a log file is going
                    to be created that contains all logging output
    :param resources: own a private logger and its handlers for this run
    :return: the logger object
    """
    # Keep a run-local instance out of the global registry. Overlapping
    # trackers use the same module name but have different destinations.
    if resources is None:
        logger = logging.getLogger(name)
    else:
        logger = logging.getLoggerClass()(name)

    def attach(handler: logging.Handler) -> None:
        if resources is not None:
            resources.callback(handler.close)
            resources.callback(logger.removeHandler, handler)
        logger.addHandler(handler)

    logger.setLevel(level)

    if root:
        # create handler for console
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        formatter = ColorFormatter(_colored("[%(asctime)s %(name)s]: ", "green") + "%(message)s",
                                   datefmt="%m/%d %H:%M:%S")
        console_handler.setFormatter(formatter)
        attach(console_handler)
        logger.propagate = False # otherwise root logger prints things again

        if log_dir is not None:
            # add handler to log to a file
            log_dir = Path(log_dir)
            if not log_dir.exists():
                logger.info(f"Logging directory {log_dir} does not exist and will be created")
                log_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S-%f")
            log_file = log_dir / f"{timestamp}.log"

            file_formatter = logging.Formatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s",
                                          datefmt="%m/%d %H:%M:%S")
            file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
            attach(file_handler)
            file_handler.setLevel(level)
            file_handler.setFormatter(file_formatter)

    return logger
