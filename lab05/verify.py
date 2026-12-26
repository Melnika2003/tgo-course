from lab05.generate import parse

REFUSAL = "нет данных"


def normalize(text):
    return "".join(c for c in text.lower().replace("ё", "е") if c.isalnum())


def refusal(answer):
    return "нетданных" in normalize(answer)


def verify(rows, requests, generator):
    repeat = []
    pending = []
    for row, (question, fragments) in zip(rows, requests):
        answer = row["rag"]
        row.update(verdict="", raw_verifier="", rag_verified=answer)
        if not answer or refusal(answer):
            continue
        source = row["rag_source"]
        if source is None or not 1 <= source <= len(fragments):
            row.update(verdict="нет", rag_verified=REFUSAL)
            continue
        # Номер оставляем таким же, как в исходной пятёрке.
        repeat.append((question, [fragments[source - 1]], source))
        pending.append(row)

    raw, tokens, seconds = generator.generate(repeat)
    for row, text in zip(pending, raw):
        row["raw_verifier"] = text
        answer, _ = parse(text)
        a, b = normalize(row["rag"]), normalize(answer)
        if a and b and not refusal(answer) and (a in b or b in a):
            row["verdict"] = "да"
        else:
            row.update(verdict="нет", rag_verified=REFUSAL)
    return tokens, seconds
