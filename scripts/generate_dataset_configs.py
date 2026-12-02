"""Создать TOML для отзывов и метаданных Hugging Face в формате Amazon Reviews 2023."""

import argparse
import json
import os
import re
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen


HUB = "https://huggingface.co"
PROJECT = Path(__file__).resolve().parents[1]
REVIEWS_DIR = "raw/review_categories"
META_DIR = "raw/meta_categories"
SHORT_NAMES = {"Beauty_and_Personal_Care": "beauty", "Toys_and_Games": "toys"}


def parse_dataset_url(url):
    parsed = urlsplit(url)
    parts = [unquote(part) for part in parsed.path.strip("/").split("/")]
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co":
        raise ValueError("Ожидается HTTPS-ссылка на датасет Hugging Face")
    if len(parts) < 3 or parts[0] != "datasets" or not all(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part) for part in parts[1:3]
    ):
        raise ValueError("Ссылка должна содержать /datasets/владелец/датасет")

    repo = "/".join(parts[1:3])
    if len(parts) == 3:
        return repo, "main", None
    if len(parts) < 5 or parts[3] not in {"tree", "blob", "resolve", "raw"}:
        raise ValueError("Используйте ссылку на репозиторий, ревизию или JSONL-файл")

    path = "/".join(parts[5:])
    category = None
    if parts[3] != "tree":
        if path.startswith(REVIEWS_DIR + "/") and path.endswith(".jsonl"):
            category = parts[-1].removesuffix(".jsonl")
        elif path.startswith(META_DIR + "/meta_") and path.endswith(".jsonl"):
            category = parts[-1].removeprefix("meta_").removesuffix(".jsonl")
        else:
            raise ValueError("По ссылке должен быть JSONL из raw/review_categories или raw/meta_categories")
    return repo, parts[4], category


def read_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def file_info(entry, base_url):
    path = entry["path"]
    digest = (entry.get("lfs") or {}).get("oid", "")
    size = entry.get("size", 0)
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or size <= 0:
        raise ValueError(f"Hugging Face не вернул размер и SHA-256 для {path}")
    return {"path": path, "url": f"{base_url}/{quote(path)}", "size": size, "sha256": digest}


def render_toml(root, reviews, meta):
    lines = [
        "# Пути внутри датасета отсчитываются от root. URL указывает на неизменяемую ревизию.",
        f"root = {json.dumps(root, ensure_ascii=False)}",
    ]
    for section, info in (("reviews", reviews), ("meta", meta)):
        lines.extend(("", f"[{section}]"))
        lines.extend(f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in info.items())
    lines.extend(("", "[preparation]", "min_rating = 4",
                  "validation_start = 2022-01-01T00:00:00Z",
                  "test_start = 2023-01-01T00:00:00Z"))
    return "\n".join(lines) + "\n"


def generate_configs(url, requested, output_dir, data_root=None):
    repo, revision, linked_category = parse_dataset_url(url)
    api = f"{HUB}/api/datasets/{repo}"
    commit = read_json(f"{api}/revision/{quote(revision, safe='')}").get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Hugging Face не вернул точную ревизию для {repo}")

    tree = f"{api}/tree/{commit}"
    reviews = {
        Path(entry["path"]).stem: entry
        for entry in read_json(f"{tree}/{REVIEWS_DIR}")
        if entry["type"] == "file" and entry["path"].endswith(".jsonl")
    }
    meta = {
        Path(entry["path"]).stem.removeprefix("meta_"): entry
        for entry in read_json(f"{tree}/{META_DIR}")
        if entry["type"] == "file" and Path(entry["path"]).name.startswith("meta_")
        and entry["path"].endswith(".jsonl")
    }
    paired = sorted(reviews.keys() & meta.keys())
    if not paired:
        raise ValueError("В репозитории нет пар JSONL с отзывами и метаданными в формате Amazon Reviews")

    slugs = {category: SHORT_NAMES.get(category, category.lower()) for category in paired}
    lookup = {name.casefold(): category for category, slug in slugs.items() for name in (category, slug)}
    requested = requested or ([linked_category] if linked_category else paired)
    unknown = [name for name in requested if name.casefold() not in lookup]
    if unknown:
        raise ValueError(f"Нет пары отзывов и метаданных для {', '.join(unknown)}. "
                         f"Доступные категории: {', '.join(paired)}")
    selected = list(dict.fromkeys(lookup[name.casefold()] for name in requested))

    output_dir = output_dir.resolve()
    data_root = data_root or PROJECT / repo.split("/")[-1]
    root = os.path.relpath(data_root.resolve(), output_dir)
    base_url = f"{HUB}/datasets/{repo}/resolve/{commit}"
    configs = {}
    for category in selected:
        slug = slugs[category]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", slug) or slug in configs:
            raise ValueError(f"Неоднозначное имя конфига для категории {category}: {slug}")
        configs[slug] = render_toml(
            root, file_info(reviews[category], base_url), file_info(meta[category], base_url),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for slug, contents in configs.items():
        path = output_dir / f"{slug}.toml"
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(contents)
        except FileExistsError:
            print(f"Уже существует: {path}")
        else:
            print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Ссылка на датасет, ревизию или файл отзывов/метаданных")
    parser.add_argument("--category", nargs="+", help="Категории, например books beauty toys")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "configs/datasets")
    parser.add_argument("--data-root", type=Path, help="Локальный корень данных")
    args = parser.parse_args()
    try:
        generate_configs(args.url, args.category, args.output_dir, args.data_root)
    except URLError as error:
        parser.exit(1, f"Ошибка запроса к Hugging Face: {error}. "
                       "Проверьте ссылку и наличие папок raw/review_categories и raw/meta_categories.\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
