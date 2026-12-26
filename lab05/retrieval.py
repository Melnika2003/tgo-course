import json
import os
import re
from pathlib import Path
from urllib.request import urlopen

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModel, AutoTokenizer

ENCODER = "intfloat/multilingual-e5-small"
URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"
HERE = Path(__file__).resolve().parent
K = 5


def load_data(folder=None):
    folder = folder or os.getenv("LAB_DATA")

    def read(name):
        if folder:
            return json.loads((Path(folder) / name).read_text(encoding="utf-8"))
        path = HERE / "data" / name
        if not path.exists():
            local = HERE.parent / "assignments" / "05" / "data" / name
            if local.exists():
                data = local.read_bytes()
            else:
                with urlopen(URL + name, timeout=30) as response:
                    data = response.read()
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        return json.loads(path.read_text(encoding="utf-8"))

    return read("corpus.json")["documents"], read("questions.json")


def split_documents(documents):
    chunks = []
    for doc in documents:
        heading = ""
        current = None
        for block in re.split(r"\n\s*\n", doc["text"].strip()):
            block = block.strip()
            if block.startswith("#"):
                heading = block.lstrip("#").strip()
                current = None
            elif current and len(current["text"].split()) + len(block.split()) <= 120:
                current["text"] += "\n\n" + block
            elif block:
                current = dict(id=len(chunks), doc=doc["doc"], heading=heading, text=block)
                chunks.append(current)
    return chunks


class SearchIndex:
    def __init__(self, chunks, device):
        cache = HERE.parent / ".cache" / "huggingface" / "hub"
        weights = try_to_load_from_cache(ENCODER, "model.safetensors", cache_dir=cache)
        path = os.getenv("LAB_ENCODER") or (Path(weights).parent if isinstance(weights, str) else ENCODER)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(device).eval()
        texts = [f"passage: {c['heading']}\n{c['text']}" for c in chunks]
        self.vectors = self.encode(texts)

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        for i in range(0, len(texts), 8):
            inputs = self.tokenizer(texts[i:i + 8], max_length=512, padding=True,
                                    truncation=True, return_tensors="pt").to(self.model.device)
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors.append((hidden * mask).sum(1) / mask.sum(1))
        return torch.nn.functional.normalize(torch.cat(vectors))

    def search(self, query, k=K):
        vector = self.encode(["query: " + query])[0]
        scores, ids = (self.vectors @ vector).topk(k)
        return ids.tolist(), scores.tolist()


def retrieve(chunks, questions, device):
    index = SearchIndex(chunks, device)
    rows = []
    hits = []
    for q in questions:
        top, scores = index.search(q["question"])
        hit = None
        if q["answerable"]:
            phrase = "".join(q["evidence"].split())
            hit = any(phrase in "".join(chunks[i]["text"].split()) for i in top)
            hits.append(hit)
        rows.append(dict(id=q["id"], top=top, scores=scores, hit=hit))
    return dict(encoder=ENCODER, k=K, questions=rows, hit_rate=sum(hits) / len(hits))
