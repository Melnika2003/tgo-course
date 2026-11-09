"""Лабораторная 2: токены, векторы и поиск.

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
# Модели и корпус не попадают в Git или в архив с результатами.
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
    return WORD_RE.findall(text.lower().replace("ё", "е")) #оптимальненько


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
    """Классический BPE: частоты пар взвешены частотами слов.

    Индекс pair -> номера слов позволяет обновлять только затронутые слова.
    При равных частотах выбирается лексикографически первая пара.
    """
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


E5_MODEL = "intfloat/multilingual-e5-small"


def configure_torch():
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_qwen(device):
    import torch
    from transformers import AutoModel
    # AutoModel не вычисляет ненужные для этой работы logits по всему словарю.
    return AutoModel.from_pretrained(MODEL, torch_dtype=torch.float32,
                                     attn_implementation="eager").to(device).eval()


def select_paragraphs(corpus, fast):
    selected = [line.strip() for line in corpus.splitlines()
                if 40 <= len(WORD_RE.findall(line.lower())) <= 120]
    return [{"id": i, "text": text} for i, text in enumerate(selected[:60 if fast else 500])]


def mean_pool(hidden, mask):
    return (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)


def encode_qwen(texts, model, device, contextual=True):
    import torch
    vectors = []
    with torch.inference_mode():
        for i, text in enumerate(texts):
            inputs = get_tokenizer()(text, add_special_tokens=False, return_tensors="pt").to(device)
            if contextual:
                output = model(**inputs, output_hidden_states=True, use_cache=False)
                hidden = output.hidden_states[-1]
                vector = mean_pool(hidden, inputs.attention_mask)
                del output, hidden
            else:
                vector = mean_pool(model.get_input_embeddings()(inputs.input_ids), inputs.attention_mask)
            vectors.append(vector.float().cpu())
            if len(texts) > 20 and (i + 1) % 50 == 0:
                print(f"Qwen {'contextual' if contextual else 'static'}: {i + 1}/{len(texts)}", flush=True)
    return torch.nn.functional.normalize(torch.cat(vectors), p=2, dim=1)


def encode_e5(texts, tokenizer, model, device, query=False):
    import torch
    prefix = "query: " if query else "passage: "
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            inputs = tokenizer([prefix + text for text in texts[start:start + 8]],
                               padding=True, truncation=True, max_length=512,
                               return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state
            vectors.append(mean_pool(hidden, inputs.attention_mask).float().cpu())
    return torch.nn.functional.normalize(torch.cat(vectors), p=2, dim=1)


class SearchIndex:
    """Косинусный поиск. encode_query принимает список строк и возвращает матрицу."""
    def __init__(self, paragraphs, vectors, encode_query):
        self.paragraphs = paragraphs
        self.vectors = vectors
        self.encode_query = encode_query

    def search(self, query, k=5):
        if not 1 <= k <= len(self.paragraphs):
            raise ValueError("k должен быть от 1 до числа абзацев")
        vector = self.encode_query([query])[0]
        scores = self.vectors @ vector
        # При равенстве оценок меньший id идёт первым.
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:k]
        return [self.paragraphs[i]["id"] for i in order]


@lru_cache(maxsize=1)
def get_default_search_index():
    """Индекс E5 по 500 абзацам: лениво строится один раз на процесс."""
    from transformers import AutoModel, AutoTokenizer
    device = configure_torch()
    paragraphs = select_paragraphs(load_corpus(), fast=False)
    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
    model = AutoModel.from_pretrained(E5_MODEL).to(device).eval()
    vectors = encode_e5([p["text"] for p in paragraphs], tokenizer, model, device)
    return SearchIndex(paragraphs, vectors,
                       lambda texts: encode_e5(texts, tokenizer, model, device, query=True))


def search(query, k=5, *, index=None):
    """По умолчанию поиск E5; готовый собственный индекс можно передать явно."""
    if index is None:
        index = get_default_search_index()
    return index.search(query, k)


def run_search(corpus, fast, attention_callback=None):
    import gc
    from transformers import AutoModel, AutoTokenizer
    device = configure_torch()
    paragraphs = select_paragraphs(corpus, fast)
    save_json("paragraphs.json", paragraphs)
    queries = json.loads((HERE / "queries.json").read_text(encoding="utf-8-sig"))
    for query in queries:
        hits = [p["id"] for p in paragraphs if query["answer_phrase"] in p["text"]]
        if not hits:
            raise ValueError(f"В отобранных абзацах нет ответа: {query['answer_phrase']}")
        query.update(answer_id=hits[0], top={})
    texts = [p["text"] for p in paragraphs]
    print(f"Поиск: {len(paragraphs)} абзацев, устройство {device}", flush=True)
    qwen = load_qwen(device)
    for method in ("static", "contextual"):
        encoder = lambda batch, contextual=(method == "contextual"): encode_qwen(batch, qwen, device, contextual)
        index = SearchIndex(paragraphs, encoder(texts), encoder)
        for q in queries:
            q["top"][method] = index.search(q["query"], 5)
        del index, encoder
    if attention_callback is not None:
        attention_callback(qwen, device)
    del qwen
    gc.collect()
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()
    e5_tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
    e5 = AutoModel.from_pretrained(E5_MODEL).to(device).eval()
    index = SearchIndex(paragraphs, encode_e5(texts, e5_tokenizer, e5, device),
                        lambda batch: encode_e5(batch, e5_tokenizer, e5, device, query=True))
    for q in queries:
        q["top"]["e5"] = index.search(q["query"], 5)
    recall = {method: sum(q["answer_id"] in q["top"][method] for q in queries) / len(queries)
              for method in ("static", "contextual", "e5")}
    save_json("search.json", {"k": 5, "n_paragraphs": len(paragraphs), "queries": queries,
                              "recall_at_k": recall})
    print(f"Recall@5: {recall}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    start = time.perf_counter()
    corpus = load_corpus()
    run_tokenization(corpus, args.fast)
    run_search(corpus, args.fast)
    print(f"Готово за {time.perf_counter() - start:.1f} с", flush=True)


if __name__ == "__main__":
    main()
