import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab06.prepare import prepare, read_data
from lab06.metrics import VARIANTS, evaluate

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
JOURNAL = ARTIFACTS / "requests.jsonl"


def run_server(args, questions):
    executable = shutil.which(args.server)
    if not executable:
        raise FileNotFoundError("Не найден llama-server. Укажите путь через --server или LAB_SERVER.")
    models = {}
    for variant in VARIANTS:
        files = [HERE / "models" / f"qwen3-0.6b-{variant}.gguf"]
        if variant == "bf16" and args.bf16_shard:
            files.append(args.bf16_shard)
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f"Нет файла весов {path}")
        models[variant] = files

    from lab06.benchmark import benchmark

    version = subprocess.check_output([executable, "--version"], stderr=subprocess.STDOUT,
                                      text=True).strip().splitlines()[0]
    documents = read_data("corpus.json", args.data)["documents"]
    requests = prepare(documents, questions)
    # Старый журнал оставляем до конца прогона на случай сбоя сервера.
    temp = JOURNAL.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as file:
        for variant, files in models.items():
            benchmark(executable, version, variant, files, requests, file)
    temp.replace(JOURNAL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="пересчитать метрики по журналу")
    parser.add_argument("--data", type=Path, default=os.getenv("LAB_DATA"))
    parser.add_argument("--server", default=os.getenv("LAB_SERVER", "llama-server"))
    parser.add_argument("--bf16-shard", type=Path, help="вторая часть BF16, если файл разбит")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    questions = read_data("questions.json", args.data)
    if not args.fast:
        run_server(args, questions)
    if not JOURNAL.exists():
        raise FileNotFoundError("Нет requests.jsonl. Сначала запустите полный прогон.")

    with JOURNAL.open(encoding="utf-8") as file:
        report = evaluate([json.loads(line) for line in file if line.strip()], questions)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (ARTIFACTS / "metrics.json").write_text(text + "\n", encoding="utf-8")
    for variant, values in report["variants"].items():
        print(f"{variant}: {values['correct']:.1%} верных, p95 {values['total_p95']:.2f} с")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
