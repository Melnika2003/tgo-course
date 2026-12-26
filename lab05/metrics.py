from collections import Counter

from lab05.verify import normalize, refusal


def outcome(q, answer):
    if refusal(answer):
        return "refusal_wrong" if q["answerable"] else "refusal_correct"
    if answer and any(normalize(ref) in normalize(answer) for ref in q["answers"]):
        return "correct"
    return "fabricated"


def evaluate(questions, rows, costs):
    n = len(questions)
    known = sum(q["answerable"] for q in questions)
    modes = {}
    for mode, (tokens, seconds) in costs.items():
        counts = Counter(outcome(q, row[mode]) for q, row in zip(questions, rows))
        modes[mode] = {
            "correct": counts["correct"] / known,
            "fabricated": counts["fabricated"] / n,
            "refusal_correct": counts["refusal_correct"] / (n - known),
            "refusal_wrong": counts["refusal_wrong"] / known,
            "invalid": sum(not row[mode] for row in rows),
            "prompt_tokens": tokens / n,
            "sec_per_question": round(seconds / n, 4),
        }

    checked = [(row["verdict"] == "нет", outcome(q, row["rag"]) == "fabricated")
               for q, row in zip(questions, rows) if row["verdict"]]
    flagged = sum(mark for mark, _ in checked)
    fabricated = sum(error for _, error in checked)
    caught = sum(mark and error for mark, error in checked)
    verifier = {
        "checked": len(checked), "flagged": flagged,
        "precision": caught / flagged if flagged else 0,
        "recall": caught / fabricated if fabricated else 0,
    }
    return dict(n_questions=n, n_unanswerable=n - known, modes=modes, verifier=verifier)
