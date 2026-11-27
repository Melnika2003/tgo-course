import argparse
import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from time import perf_counter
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
LR = 1e-3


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


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def window_loss(model, tokens, starts, offsets):
    windows = tokens[starts[:, None] + offsets].to(model.token_embedding.weight.device)
    logits = model(windows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))


@torch.inference_mode()
def evaluate(model, tokens, offsets):
    starts = torch.linspace(0, len(tokens) - CONTEXT - 1, 20, dtype=torch.long)
    model.eval()
    loss = window_loss(model, tokens, starts, offsets).item()
    model.train()
    return loss


def train_model(model, train, val, steps, batch, log_every):
    offsets = torch.arange(CONTEXT + 1)
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rows = []

    def record(step, train_loss):
        val_loss = evaluate(model, val, offsets)
        rows.append((step, train_loss, val_loss))
        print(f"{step:4d}/{steps}: train={train_loss:.4f} val={val_loss:.4f}", flush=True)

    record(0, evaluate(model, train, offsets))
    running_loss = 0.0
    for step in range(1, steps + 1):
        starts = torch.randint(len(train) - CONTEXT, (batch,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = window_loss(model, train, starts, offsets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if step % log_every == 0:
            record(step, running_loss / log_every)
            running_loss = 0.0
    return rows


def save_json(name, data):
    (ARTIFACTS / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="200 шагов вместо 2000")
    parser.add_argument("--bpe", type=Path, default=BPE, help="путь к слияниям BPE")
    args = parser.parse_args()

    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(SEED)
    tokenizer = BPETokenizer(HERE / args.bpe)
    train, val = prepare_data(tokenizer)
    model = TinyDecoder(tokenizer).to(device)
    steps, batch, log_every = (200, 16, 25) if args.fast else (2000, 32, 100)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{device}: {n_params:,} параметров, {len(train):,}/{len(val):,} токенов", flush=True)
    started = perf_counter()
    rows = train_model(model, train, val, steps, batch, log_every)
    train_minutes = (perf_counter() - started) / 60

    ARTIFACTS.mkdir(exist_ok=True)
    save_json("tiny_config.json", {
        "vocab_size": len(tokenizer.tokens),
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_ff": D_FF,
        "context": CONTEXT,
        "n_params": n_params,
        "steps": steps,
        "batch": batch,
        "lr": LR,
        "seed": SEED,
        "train_tokens": len(train),
        "val_tokens": len(val),
        "bpe_merges": len(tokenizer.ranks),
        "train_minutes": round(train_minutes, 3),
        "device": str(device),
    })
    with (ARTIFACTS / "train_curve.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("step", "train_loss", "val_loss"))
        writer.writerows((step, f"{train_loss:.6f}", f"{val_loss:.6f}")
                         for step, train_loss, val_loss in rows)


if __name__ == "__main__":
    main()
