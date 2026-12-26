import argparse
import csv
import json
import sys
from pathlib import Path

from peft import PeftModel

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab04.reviews import DATASET, MODEL, STARS, load_reviews, sample_reviews, tokenizer
from lab04.model import load_model, measure
from lab04.generate import predict
from lab04.metrics import parse, scores

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER = ARTIFACTS / "adapter"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="первые 24 отзыва")
    parser.add_argument("--data", type=Path, help="локальная папка Georeview")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    data = load_reviews(args.data)
    examples = sample_reviews(data["validation"], 1)
    test = data["test"][:24 if args.fast else 1000]
    labels = [y + 1 for y in test["label"]]
    rows = [dict(idx=i, label=y) for i, y in enumerate(labels)]

    tok = tokenizer()
    model = load_model().eval()
    device = model.device.type
    report = {
        "model": MODEL, "dataset": DATASET, "device": device,
        "fast": args.fast, "n_test": len(labels),
        "class_counts": {y: labels.count(y) for y in STARS}, "modes": {}
    }
    modes = ["zero_shot", "few_shot"]
    if (ADAPTER / "adapter_model.safetensors").exists():
        modes.append("adapter")
    else:
        report["note"] = "Адаптер отсутствует. Сначала выполните train.ipynb."

    for mode in modes:
        print(mode, flush=True)
        if mode == "adapter":
            model = PeftModel.from_pretrained(model, ADAPTER).eval()
        with measure(device) as stats:
            raw, length = predict(model, tok, test["text"], examples if mode == "few_shot" else ())
        predictions = [parse(answer) for answer in raw]
        for row, answer, rating in zip(rows, raw, predictions):
            row[mode] = rating
            row["raw_" + mode] = answer
        metrics = scores(labels, predictions)
        metrics["prompt_tokens"] = length
        metrics["sec_per_example"] = stats["seconds"] / len(labels)
        metrics["peak_memory_gb"] = stats["peak_memory_gb"]
        report["modes"][mode] = metrics
        print(f'Accuracy {metrics["accuracy"]:.3f}, macro-F1 {metrics["f1_macro"]:.3f}')

    columns = ["idx", "label", *modes] + ["raw_" + m for m in modes]
    with (ARTIFACTS / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (ARTIFACTS / "metrics.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
