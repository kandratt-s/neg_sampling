"""Собрать CSR-матрицу пользователи × товары для implicit ALS."""

import sys
from functools import partial
from pathlib import Path

if not __package__:  # python pipeline/als.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.tools.cli import run_cli
from pipeline.tools.model_inputs import prepare_model, write_csr


def write_als(pairs, axes, output):
    write_csr(pairs, axes, output, row="user", col="item", dtype="float32")


prepare = partial(prepare_model, version=1, model="als", output="user_items.npz", writer=write_als)


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, model="als"))
