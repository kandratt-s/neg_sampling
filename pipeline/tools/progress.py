"""Прогресс длительных операций пайплайна."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic

from tqdm import tqdm


UPDATE_SECONDS = 10


@dataclass(frozen=True)
class Progress:
    label: str
    enabled: bool = False

    def __call__(self, message: str) -> None:
        if self.enabled:
            tqdm.write(f"{self.label} · {message}", file=sys.stderr)
            sys.stderr.flush()

    @contextmanager
    def step(self, message: str) -> Iterator[None]:
        """Показывать время операции, когда библиотека не сообщает долю выполнения."""
        if not self.enabled:
            yield
            return

        self(message)
        started = monotonic()
        done = Event()

        def update():
            while not done.wait(UPDATE_SECONDS):
                self(f"{message} · прошло {monotonic() - started:.0f} с")

        timer = Thread(target=update, daemon=True)
        timer.start()
        try:
            yield
        finally:
            done.set()
            timer.join()
        elapsed = monotonic() - started
        if elapsed >= 1:
            self(f"{message} · готово за {elapsed:.1f} с")
