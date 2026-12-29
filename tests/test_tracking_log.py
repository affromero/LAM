import io
import logging
import tempfile
import threading
import unittest
from collections.abc import Callable
from contextlib import closing, redirect_stdout
from pathlib import Path
from typing import Protocol
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
    ScalarEvent,
)

from vhap.util.tracking_log import TrackingLog


class ScalarLog(Protocol):
    """The TensorBoard reader methods used to verify flushed events."""

    def Reload(self) -> "ScalarLog": ...
    def Scalars(self, tag: str) -> list[ScalarEvent]: ...


read_events: Callable[[str], ScalarLog] = EventAccumulator


class TrackingLogTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.console = io.StringIO()
        capture = redirect_stdout(self.console)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def test_overlapping_jobs_leave_other_handlers_untouched(self) -> None:
        shared = logging.getLogger(__name__)
        unrelated = logging.StreamHandler(io.StringIO())
        self.addCleanup(unrelated.close)
        shared.addHandler(unrelated)
        self.addCleanup(shared.removeHandler, unrelated)
        original = shared.handlers.copy()

        first = TrackingLog(__name__, self.directory / "first")
        self.addCleanup(first.close)
        with closing(
            TrackingLog(__name__, self.directory / "second")
        ) as other:
            first.logger.info("first message")
            first.close()
            first.close()
            other.logger.info("second message")
            self.assertEqual(shared.handlers, original)
            self.assertFalse(self.console.closed)

        for job, peer in [("first", "second"), ("second", "first")]:
            (log,) = (self.directory / job).glob("*.log")
            lines = log.read_text(encoding="utf-8")
            self.assertIn(f"{job} message", lines)
            self.assertNotIn(f"{peer} message", lines)
            self.assertEqual(
                self.console.getvalue().count(f"{job} message"), 1
            )
        self.assertEqual(first.logger.handlers, [])
        self.assertEqual(other.logger.handlers, [])

    def test_each_run_flushes_scalars_and_stops_its_thread(self) -> None:
        initial = set(threading.enumerate())
        for index in range(5):
            directory = self.directory / str(index)
            with closing(TrackingLog(__name__, directory)) as log:
                log.writer.add_scalar("progress", index, global_step=index)
                (handler,) = [
                    item
                    for item in log.logger.handlers
                    if isinstance(item, logging.FileHandler)
                ]
                stream = handler.stream
                if stream is None:
                    self.fail("The log file never opened")
            self.assertTrue(stream.closed)
            self.assertEqual(log.logger.handlers, [])
            self.assertFalse(set(threading.enumerate()) - initial)
            events = read_events(str(directory)).Reload()
            (scalar,) = events.Scalars("progress")
            self.assertEqual((scalar.step, scalar.value), (index, index))

    def test_failed_startup_closes_the_file(self) -> None:
        files: list[logging.FileHandler] = []
        open_file = logging.FileHandler

        def remember_file(
            filename: Path, mode: str, encoding: str
        ) -> logging.FileHandler:
            handler = open_file(filename, mode=mode, encoding=encoding)
            files.append(handler)
            return handler

        with (
            patch("logging.FileHandler", remember_file),
            patch(
                "vhap.util.tracking_log.SummaryWriter",
                side_effect=OSError("event file unavailable"),
            ),
            self.assertRaisesRegex(OSError, "event file unavailable"),
        ):
            TrackingLog(__name__, self.directory)
        self.assertTrue(files)
        self.assertTrue(all(handler.stream is None for handler in files))
        self.assertFalse(self.console.closed)

    def test_failure_finishes_media_before_closing_the_log(self) -> None:
        ready = threading.Event()
        release = threading.Event()

        def finish_media() -> None:
            ready.set()
            if release.wait(timeout=5):
                log.logger.info("media written")

        with (
            self.assertRaisesRegex(ValueError, "bad frame"),
            closing(TrackingLog(__name__, self.directory)) as log,
        ):
            worker = threading.Thread(target=finish_media)
            log.start_media(worker)
            self.assertTrue(ready.wait(timeout=5))
            release.set()
            raise ValueError("bad frame")

        self.assertFalse(worker.is_alive())
        (path,) = self.directory.glob("*.log")
        self.assertIn("media written", path.read_text(encoding="utf-8"))
        self.assertEqual(log.logger.handlers, [])
