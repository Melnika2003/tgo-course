from collections import Counter
from math import ceil
from statistics import mean

from lab06.prepare import CTX_SIZE, ENCODER, K, MODEL

VARIANTS = ("bf16", "q8_0", "q4_k_m")


def normalize(text):
    return "".join(c for c in text.lower().replace("ё", "е") if c.isalnum())


def outcome(question, answer):
    text = normalize(answer or "")
    if "нетданных" in text:
        return "refusal_wrong" if question["answerable"] else "refusal_correct"
    if question["answerable"] and any(normalize(a) in text for a in question["answers"]):
        return "correct"
    return "fabricated"


def p95(times):
    return sorted(times)[ceil(0.95 * len(times)) - 1]


def summarize(records, questions):
    rows = [r for r in records if not r["warmup"]]
    if sorted(r["id"] for r in rows) != sorted(questions) or len(rows) == len(records):
        raise ValueError("Для каждого варианта нужны прогрев и по одному ответу на каждый вопрос")

    counts = Counter(outcome(questions[r["id"]], r["answer"]) for r in rows)
    n = len(rows)
    known = sum(q["answerable"] for q in questions.values())
    times = [r["total_sec"] for r in rows]
    tokens = sum(r["output_tokens"] for r in rows)
    generation = sum(r["total_sec"] - r["ttft_sec"] for r in rows)
    return {
        "file": rows[0]["file"],
        "file_bytes": rows[0]["file_bytes"],
        "rss_bytes": max(r["rss_bytes"] for r in records),
        "n_requests": n,
        "ttft_mean": mean(r["ttft_sec"] for r in rows),
        "total_mean": mean(times),
        "total_p95": p95(times),
        "tokens_per_second": tokens / generation,
        "prompt_tokens_mean": mean(r["prompt_tokens"] for r in rows),
        "output_tokens_total": tokens,
        "refusal_rate": (counts["refusal_correct"] + counts["refusal_wrong"]) / n,
        "correct": counts["correct"] / known,
        "fabricated": counts["fabricated"] / n,
        "refusal_correct": counts["refusal_correct"] / (n - known),
        "refusal_wrong": counts["refusal_wrong"] / known,
        "invalid": sum(r["answer"] is None for r in rows),
    }


def evaluate(journal, questions):
    references = {q["id"]: q for q in questions}
    variants = {}
    for variant in VARIANTS:
        records = [r for r in journal if r["variant"] == variant]
        variants[variant] = summarize(records, references)
    return dict(model=MODEL, encoder=ENCODER, server=journal[0]["server"], k=K,
                ctx_size=CTX_SIZE, n_questions=len(questions), variants=variants)
