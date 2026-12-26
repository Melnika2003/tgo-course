import argparse
import csv
import json
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab05.retrieval import ENCODER, K, load_data, retrieve, split_documents
from lab05.generate import MODEL, Generator, parse
from lab05.metrics import evaluate
from lab05.verify import verify

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def save_json(name, data):
    text = json.dumps(data, ensure_ascii=False, indent=2)
    (ARTIFACTS / name).write_text(text + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="первые 10 вопросов")
    parser.add_argument("--data", type=Path, help="папка с corpus.json и questions.json")
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    torch.set_num_threads(min(8, torch.get_num_threads()))

    documents, questions = load_data(args.data)
    if args.fast:
        questions = questions[:10]
    chunks = split_documents(documents)
    save_json("chunks.json", chunks)
    print(f"Фрагментов: {len(chunks)}, вопросов: {len(questions)}", flush=True)
    retrieval = retrieve(chunks, questions, device)
    save_json("retrieval.json", retrieval)
    print(f"Попадания: {retrieval['hit_rate']:.1%}", flush=True)

    generator = Generator(device)
    plain = [(q["question"], []) for q in questions]
    rag = [(q["question"], [chunks[i] for i in found["top"]])
           for q, found in zip(questions, retrieval["questions"])]
    rows = [dict(id=q["id"], answerable=int(q["answerable"])) for q in questions]
    costs = {}
    for mode, requests in [("no_search", plain), ("rag", rag)]:
        print(mode, flush=True)
        raw, tokens, seconds = generator.generate(requests)
        costs[mode] = tokens, seconds
        for row, text in zip(rows, raw):
            row[mode], source = parse(text)
            row["raw_" + mode] = text
            if mode == "rag":
                row["rag_source"] = source

    print("Проверка", flush=True)
    extra_tokens, extra_seconds = verify(rows, rag, generator)
    tokens, seconds = costs["rag"]
    costs["rag_verified"] = tokens + extra_tokens, seconds + extra_seconds

    columns = ["id", "answerable", "no_search", "rag", "rag_source", "verdict",
               "rag_verified", "raw_no_search", "raw_rag", "raw_verifier"]
    with (ARTIFACTS / "answers.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    report = dict(model=MODEL, encoder=ENCODER, fast=args.fast, device=device,
                  k=K, n_chunks=len(chunks), **evaluate(questions, rows, costs))
    save_json("metrics.json", report)
    for mode, values in report["modes"].items():
        print(f"{mode}: верных {values['correct']:.1%}")


if __name__ == "__main__":
    main()
