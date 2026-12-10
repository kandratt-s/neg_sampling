"""Собрать CSR-матрицу пользователи × товары для implicit ALS."""

import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

if not __package__:  # python pipeline/als.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from numpy.typing import NDArray

from pipeline.tools.artifacts import _Progress
from pipeline.tools.cli import run_cli
from pipeline.tools.model_inputs import Scorer, build_model, write_csr


DEFAULTS = {
    "factors": 64, "regularization": 0.01, "alpha": 1.0, "iterations": 15,
    "random_state": 42, "num_threads": 4, "use_native": True, "use_cg": True,
    "calculate_training_loss": False,
}
OUTPUT = "user_items.npz"
# Общая подготовка сохраняет CSR с пользователями по строкам и товарами по столбцам.
prepare = partial(build_model, model="als", output=OUTPUT,
                  writer=partial(write_csr, row="user", col="item", dtype="float32"))


def fit(path: Path, params: Mapping[str, Any], report: _Progress) -> dict[str, NDArray[Any]]:
    """Обучить implicit ALS на CSR пользователей и товаров и вернуть факторы для NPZ.

    Для входа без положительных пар возвращаются нулевые факторы нужной размерности.
    """
    from implicit.cpu.als import AlternatingLeastSquares
    from scipy.sparse import load_npz
    from threadpoolctl import threadpool_limits

    report("чтение матрицы взаимодействий")
    interactions = load_npz(path)
    if not interactions.nnz:
        users, items = interactions.shape
        factors = params["factors"]
        return {"user_factors": np.zeros((users, factors), dtype=np.float32),
                "item_factors": np.zeros((items, factors), dtype=np.float32)}
    iterations = params["iterations"]

    def completed(iteration: int, elapsed: float, _loss: float | None) -> None:
        """Сообщить номер завершённой итерации ALS и её время в секундах."""
        report(f"ALS — итерация {iteration + 1}/{iterations} ({elapsed:.1f} с)")

    report(f"обучение ALS — {iterations} итераций, {interactions.nnz:,} положительных пар")
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(**params)
        callback = completed if report.enabled else None
        model.fit(interactions, show_progress=False, callback=callback)
    return {"user_factors": model.user_factors, "item_factors": model.item_factors}


def scorer(arrays: Mapping[str, NDArray[Any]], shape: tuple[int, int]) -> Scorer:
    """Проверить размеры факторов ALS и построить функцию оценки кандидатов.

    Балл товара равен скалярному произведению его факторов с факторами пользователя.
    """
    users, items = shape
    user_factors, item_factors = arrays["user_factors"], arrays["item_factors"]
    if (user_factors.ndim != 2 or item_factors.ndim != 2
            or user_factors.shape != (users, item_factors.shape[1]) or item_factors.shape[0] != items):
        raise ValueError("Размер сохранённых факторов ALS не совпадает со словарями")
    return lambda user, history, candidates: item_factors[candidates] @ user_factors[user]


if __name__ == "__main__":
    raise SystemExit(run_cli(__doc__, prepare, min_rating=True, input_arg="train", partition=True))
