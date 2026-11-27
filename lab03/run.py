import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "lab02" / "artifacts" / "bpe.json"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_WORD = "</w>"
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 4 * D_MODEL
CONTEXT = 128
SEED = 0


def words(text):
    return WORD_RE.findall(text.lower().replace("ё", "е"))


def load_corpus():
    for path in (HERE / "corpus.txt", HERE.parent / "lab02" / "corpus.txt"):
        if path.is_file():
            return path.read_text(encoding="utf-8-sig")
    with urlopen(CORPUS_URL, timeout=120) as response:
        text = response.read().decode("utf-8-sig")
    (HERE / "corpus.txt").write_text(text, encoding="utf-8")
    return text


class BPETokenizer:
    def __init__(self, path):
        merges = json.loads(path.read_text(encoding="utf-8"))["merges"]
        self.ranks = {tuple(pair): rank for rank, pair in enumerate(merges)}
        symbols = {END_WORD, "-"}
        symbols.update(chr(code) for code in range(ord("а"), ord("я") + 1))
        for left, right in self.ranks:
            symbols.update((left, right, left + right))
        self.tokens = sorted(symbols)
        self.ids = {token: index for index, token in enumerate(self.tokens)}

    @lru_cache(maxsize=65536)
    def encode_word(self, word):
        tokens = [*word, END_WORD]
        while len(tokens) > 1:
            pairs = zip(tokens, tokens[1:])
            candidates = [(self.ranks[pair], i) for i, pair in enumerate(pairs) if pair in self.ranks]
            if not candidates:
                break
            _, i = min(candidates)
            tokens[i:i + 2] = [tokens[i] + tokens[i + 1]]
        return tuple(self.ids[token] for token in tokens)

    def encode_words(self, sequence):
        return [index for word in sequence for index in self.encode_word(word)]

    def decode(self, ids):
        return "".join(self.tokens[index] for index in ids).replace(END_WORD, " ").strip()


def prepare_data(tokenizer):
    corpus_words = words(load_corpus())
    split = len(corpus_words) * 9 // 10
    train = torch.tensor(tokenizer.encode_words(corpus_words[:split]), dtype=torch.long)
    val = torch.tensor(tokenizer.encode_words(corpus_words[split:]), dtype=torch.long)
    if min(train.numel(), val.numel()) <= CONTEXT:
        raise ValueError(f"В каждой части корпуса нужно больше {CONTEXT} токенов")
    return train, val


class CausalAttention(nn.Module):
    def __init__(self, width, n_heads, context):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = width // n_heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
        scores = scores.masked_fill(self.future[:length, :length], float("-inf"))
        context = F.softmax(scores, dim=-1) @ v
        return self.proj(context.transpose(1, 2).reshape(batch, length, width))


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(D_MODEL)
        self.attn = CausalAttention(D_MODEL, N_HEADS, CONTEXT)
        self.ff_norm = nn.LayerNorm(D_MODEL)
        self.ff = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Linear(D_FF, D_MODEL))

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.ff(self.ff_norm(x))


class TinyDecoder(nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        vocab_size = len(tokenizer.tokens)
        self.token_embedding = nn.Embedding(vocab_size, D_MODEL)
        self.position_embedding = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks = nn.Sequential(*(DecoderBlock() for _ in range(N_LAYERS)))
        self.norm = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, vocab_size, bias=False)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.lm_head(self.norm(self.blocks(x)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="быстрый режим")
    parser.add_argument("--bpe", type=Path, default=BPE, help="путь к слияниям BPE")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    tokenizer = BPETokenizer(HERE / args.bpe)
    train, val = prepare_data(tokenizer)
    model = TinyDecoder(tokenizer)
    with torch.inference_mode():
        logits = model(train[:CONTEXT].unsqueeze(0))
    print(f"Токены: {len(train)} train, {len(val)} val")
    print(f"Слияния: {len(tokenizer.ranks)}; словарь: {len(tokenizer.tokens)}")
    print(f"Параметры: {sum(p.numel() for p in model.parameters())}; logits: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
