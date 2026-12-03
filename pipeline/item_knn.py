"""Собрать бинарную CSR-матрицу товары × пользователи для Item-KNN."""

import sys
from functools import partial
from pathlib import Path

if not __package__:  # python pipeline/item_knn.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.tools.cli import run_cli
from pipeline.tools.model_inputs import build_model, prepare_model, write_csr


def write_item_knn(pairs, axes, output):
    write_csr(pairs, axes, output, row="item", col="user", dtype="bool")


OUTPUT = "item_users.npz"
build_input = partial(build_model, version=1, model="item_knn", output=OUTPUT, writer=write_item_knn)
prepare = partial(prepare_model, model="item_knn")


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, model="item_knn", input_arg="train"))
