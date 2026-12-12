"""Сообщения о ходе обучения и ранжирования."""

import sys
from dataclasses import dataclass

from tqdm import tqdm


@dataclass(frozen=True)
class Progress:
    label: str
    enabled: bool = False

    def __call__(self, message: str) -> None:
        if self.enabled:
            tqdm.write(f"{self.label}: {message}", file=sys.stderr)
