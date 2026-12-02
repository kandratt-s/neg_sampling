"""Подготовить данные для выбранных датасетов и моделей."""
import argparse
import sys
import tomllib
from pathlib import Path

if __package__:
    from .common import read_config
    from .download import download_dataset
    from .transform import MODEL_FILES, prepare_data
else:  # Прямой запуск: python pipeline/main.py
    from common import read_config
    from download import download_dataset
    from transform import MODEL_FILES, prepare_data


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def read_toml(path):
    with path.open("rb") as file:
        return tomllib.load(file)


def model_name(config, path):
    name = config.get("model")
    if not isinstance(name, str) or name not in MODEL_FILES:
        raise ValueError(f"{path}: model должен быть одним из {', '.join(MODEL_FILES)}")
    return name


def select_configs(paths):
    datasets = []
    models = []
    for path in paths:
        config = read_toml(path)
        if "model" in config:
            models.append(model_name(config, path))
        elif "reviews" in config:
            datasets.append(path)
        else:
            raise ValueError(f"{path}: ожидается конфиг датасета или модели")

    if not datasets:
        datasets = sorted((CONFIGS / "datasets").glob("*.toml"))
    if not models:
        for path in sorted((CONFIGS / "models").glob("*.toml")):
            models.append(model_name(read_toml(path), path))
    if not datasets or not models:
        raise ValueError("Нужны конфиги датасетов и моделей")
    return tuple(dict.fromkeys(datasets)), tuple(dict.fromkeys(models))


def run_pipeline(config_path: Path, models=None) -> Path:
    root, config = read_config(config_path)
    raw = download_dataset(root, config)
    return prepare_data(root, config, raw, models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, nargs="*",
                        help="TOML датасетов и моделей. Для каждого пропущенного вида берутся все конфиги.")
    args = parser.parse_args()
    try:
        datasets, models = select_configs(args.configs)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    failed = False
    for config_path in datasets:
        try:
            result = run_pipeline(config_path, models)
        except Exception as error:
            failed = True
            print(f"{config_path.stem}: {error}", file=sys.stderr, flush=True)
        else:
            print(f"{config_path.stem} [{', '.join(models)}]: {result}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
