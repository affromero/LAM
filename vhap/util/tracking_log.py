"""Logging resources owned by one tracker, including pending media writes."""

from contextlib import ExitStack, closing
from pathlib import Path
from threading import Thread

from torch.utils.tensorboard import SummaryWriter

from vhap.util.log import get_logger


class TrackingLog:
    def __init__(self, name: str, directory: Path) -> None:
        self._media: list[Thread] = []
        with ExitStack() as resources:
            self.logger = get_logger(
                name, root=True, log_dir=directory, resources=resources
            )
            self.writer = resources.enter_context(
                closing(SummaryWriter(directory))
            )
            # Media callbacks can still use the logger and the output folder.
            resources.callback(self._finish_media)
            self._cleanup = resources.pop_all()

    def start_media(self, thread: Thread) -> None:
        self._media = [item for item in self._media if item.is_alive()]
        thread.start()
        self._media.append(thread)

    def _finish_media(self) -> None:
        for thread in self._media:
            thread.join()
        self._media.clear()

    def close(self) -> None:
        self._cleanup.close()
