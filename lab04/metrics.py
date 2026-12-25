import re

STARS = range(1, 6)


def parse(text):
    digit = re.search(r"(?<!\d)[1-5](?!\d)", text)
    return int(digit[0]) if digit else None


def scores(labels, predictions):
    pairs = list(zip(labels, predictions))
    errors = [abs(y - p) for y, p in pairs if p is not None]
    f1 = {}
    for c in STARS:
        hits = sum(y == p == c for y, p in pairs)
        count = labels.count(c) + predictions.count(c)
        f1[c] = 2 * hits / count if count else 0
    invalid = len(labels) - len(errors)
    return {
        "accuracy": errors.count(0) / len(labels),
        "f1_macro": sum(f1.values()) / len(f1),
        "f1_per_class": f1,
        "mae_stars": sum(errors) / len(errors) if errors else None,
        "invalid": invalid,
        "invalid_rate": invalid / len(labels),
    }
