"""Лабораторная 2: собственный BPE и токенизатор Qwen3.

Запуск из любой папки: python /path/to/lab02/run.py [--fast].
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import heapq
import json
import os
from pathlib import Path
import re
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
# В Windows используем диск проекта; в Linux сохраняем стандартный кэш CI.
if os.name == "nt":
    os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
MODEL = "Qwen/Qwen3-0.6B-Base"
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
EN_PARAGRAPH = (
    "The prince had been talking for almost an hour, and the guests were growing tired. "
    "Anna looked at the clock, then at the window, then at the clock again. "
    "Nobody dared to leave before the host, and the host did not seem to notice the time at all. "
    "A servant brought tea, and the conversation turned, as it always did in that house, "
    "to the war and to the emperor."
)


def words(text):
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def load_corpus():
    path = HERE / "corpus.txt"
    if not path.exists():
        with urlopen(CORPUS_URL, timeout=120) as response:
            text = response.read().decode("utf-8-sig")
        path.write_text(text, encoding="utf-8")
    return path.read_text(encoding="utf-8-sig")


def save_json(name, value):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def train_bpe(counts, num_merges, min_frequency=2):

    vocabulary = [list(word) + ["</w>"] for word in sorted(counts) if counts[word] >= min_frequency]
    frequencies = [counts[word] for word in sorted(counts) if counts[word] >= min_frequency]
    pair_counts = Counter()
    index = defaultdict(set)
    for i, symbols in enumerate(vocabulary):
        for pair, occurrences in Counter(zip(symbols, symbols[1:])).items():
            pair_counts[pair] += occurrences * frequencies[i]
            index[pair].add(i)
    heap = [(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    merges = []
    for step in range(num_merges):
        while heap:
            negative_count, pair = heapq.heappop(heap)
            if -negative_count == pair_counts[pair] and pair_counts[pair] > 0:
                break
        else:
            raise ValueError("Недостаточно пар для заданного числа слияний")
        merges.append(pair)
        changed = set()
        for i in sorted(index[pair]):
            before = vocabulary[i]
            after = []
            j = 0
            while j < len(before):
                if j + 1 < len(before) and (before[j], before[j + 1]) == pair:
                    after.append(before[j] + before[j + 1])
                    j += 2
                else:
                    after.append(before[j])
                    j += 1
            old_pairs = Counter(zip(before, before[1:]))
            new_pairs = Counter(zip(after, after[1:]))
            for p in old_pairs.keys() | new_pairs.keys():
                pair_counts[p] += (new_pairs[p] - old_pairs[p]) * frequencies[i]
                changed.add(p)
                if new_pairs[p]:
                    index[p].add(i)
                else:
                    index[p].discard(i)
            vocabulary[i] = after
        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
    return merges


def apply_bpe(word, ranks):
    symbols = list(word) + ["</w>"]
    while len(symbols) > 1:
        candidates = [(ranks[p], i) for i, p in enumerate(zip(symbols, symbols[1:])) if p in ranks]
        if not candidates:
            break
        _, i = min(candidates)
        symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
    return symbols


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def count_tokens(text):
    """Число токенов Qwen3 без автоматически добавленных спецтокенов."""
    return len(get_tokenizer()(text, add_special_tokens=False)["input_ids"])


def run_tokenization(corpus, fast):
    all_words = words(corpus)
    counts = Counter(all_words)
    merges = train_bpe(counts, 200 if fast else 1500)
    ranks = {tuple(pair): i for i, pair in enumerate(merges)}
    encoded = {word: apply_bpe(word, ranks) for word in counts}
    n_chars = sum(len(word) * freq for word, freq in counts.items())
    n_tokens = sum(len(encoded[word]) * freq for word, freq in counts.items())
    symbols = {symbol for tokens in encoded.values() for symbol in tokens}
    save_json("bpe.json", {
        "num_merges": len(merges), "vocab_size": len(symbols), "merges": merges,
        "stats": {"chars": n_chars, "words": len(all_words), "tokens_bpe": n_tokens,
                  "tokens_per_word": n_tokens / len(all_words), "compression_vs_chars": n_chars / n_tokens},
        "examples": {word: apply_bpe(word, ranks) for word in ("наполеон", "сказала", "неудовольствие")},
    })
    ru = " ".join(all_words[500:600])
    result = {"tokenizer": MODEL, "vocab_size": len(get_tokenizer()), "context_tokens": 4096}
    for lang, paragraph, n_words in (("ru", ru, 100), ("en", EN_PARAGRAPH, len(EN_PARAGRAPH.split()))):
        n = count_tokens(paragraph)
        ratio = n / n_words
        result[lang] = {"words": n_words, "tokens": n, "tokens_per_word": ratio,
                        "words_in_context": int(4096 / ratio)}
    result["example_ru"] = [get_tokenizer().decode([i]) for i in get_tokenizer()(ru, add_special_tokens=False)["input_ids"]]
    save_json("tokens_per_word.json", result)
    print(f"BPE: {len(merges)} merges; {n_chars / n_tokens:.3f} chars/token", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    start = time.perf_counter()
    run_tokenization(load_corpus(), args.fast)
    print(f"Готово за {time.perf_counter() - start:.1f} с", flush=True)


if __name__ == "__main__":
    main()
