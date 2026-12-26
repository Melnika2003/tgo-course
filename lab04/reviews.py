import os
import random
from pathlib import Path

from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
DATASET = "mteb/GeoreviewClassification"
CACHE = Path(__file__).resolve().parents[1] / ".cache" / "lab04"
SEED = 42
STARS = range(1, 6)
SYSTEM = "Определи оценку автора отзыва от 1 до 5 звёзд. 1 — худшая оценка, 5 — лучшая."


def load_reviews(path=None):
    path = path or os.getenv("LAB_DATA")
    if not path:
        path = CACHE / "data"
        if not (path / "train.parquet").exists():
            return load_dataset(DATASET)
    if (Path(path) / "train.parquet").exists():
        files = {part: str(Path(path) / f"{part}.parquet")
                 for part in ("train", "validation", "test")}
        return load_dataset("parquet", data_files=files)
    return load_from_disk(str(path))


def sample_reviews(split, count):
    rng = random.Random(SEED)
    groups = [[] for _ in STARS]
    for i, label in enumerate(split["label"]):
        groups[label].append(i)
    indices = [i for group in groups for i in rng.sample(group, count)]
    if count > 1:
        rng.shuffle(indices)
    return [(row["text"], row["label"] + 1) for row in split.select(indices)]


def model_path():
    local = CACHE / "model"
    return os.getenv("LAB_MODEL") or (local if (local / "model.safetensors").exists() else MODEL)


def tokenizer():
    return AutoTokenizer.from_pretrained(model_path(), padding_side="left")


def prompt(tok, text, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for review, stars in [*examples, (text, None)]:
        messages.append({"role": "user", "content": review + "\nОтветь одной цифрой."})
        if stars is not None:
            messages.append({"role": "assistant", "content": str(stars)})
    return tok.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, return_dict=False
    )


if __name__ == "__main__":
    from collections import Counter

    data = load_reviews()
    train = sample_reviews(data["train"], 1000)
    examples = sample_reviews(data["validation"], 1)
    print("Обучение:", sorted(Counter(y for _, y in train).items()))
    print("Примеры:", [y for _, y in examples])
    for n in (24, 1000):
        counts = Counter(y + 1 for y in data["test"][:n]["label"])
        print(f"Тест ({n}):", sorted(counts.items()))
    tok = tokenizer()
    text = data["test"][0]["text"]
    print(tok.decode(prompt(tok, text)))
    print("Добавилось токенов:", len(prompt(tok, text, examples)) - len(prompt(tok, text)))
