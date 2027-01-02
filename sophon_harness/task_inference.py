"""Share a resident native decoder between live conversation and task workers."""

from contextlib import contextmanager
from functools import wraps
from threading import Condition, Event


class TaskInference:
    """Tool work can overlap. Background decodes yield the shared model to live audio."""

    def __init__(self):
        self._condition = Condition()
        self._live_users = 0
        self._task_cancel = None
        self.live = Event()

    @contextmanager
    def _foreground(self):
        with self._condition:
            self._live_users += 1
            self.live.set()
            if self._task_cancel is not None:
                self._task_cancel.set()
                self._condition.wait_for(lambda: self._task_cancel is None)
        try:
            yield
        finally:
            with self._condition:
                self._live_users -= 1
                if not self._live_users:
                    self.live.clear()
                self._condition.notify_all()

    def foreground(self, operation):
        @wraps(operation)
        def invoke(*args, **kwargs):
            with self._foreground():
                return operation(*args, **kwargs)
        return invoke

    def foreground_stream(self, operation):
        @wraps(operation)
        def invoke(*args, **kwargs):
            with self._foreground():
                yield from operation(*args, **kwargs)
        return invoke

    @contextmanager
    def background(self, stop):
        with self._condition:
            while not stop.is_set() and (self._live_users or self._task_cancel is not None):
                self._condition.wait(timeout=0.05)
            cancelled = Event()
            if stop.is_set():
                cancelled.set()
            else:
                self._task_cancel = cancelled
        try:
            yield cancelled
        finally:
            with self._condition:
                if self._task_cancel is cancelled:
                    self._task_cancel = None
                self._condition.notify_all()

    def cancel_background(self):
        with self._condition:
            if self._task_cancel is not None:
                self._task_cancel.set()
            self._condition.notify_all()
