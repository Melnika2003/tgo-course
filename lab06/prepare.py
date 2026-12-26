import json
import os
import re
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"
MODEL = "Qwen/Qwen3-0.6B"
ENCODER = "intfloat/multilingual-e5-small"
K = 5
CTX_SIZE = 4096


def read_data(name, folder):
    if folder:
        path = Path(folder) / name
    else:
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


def prepare(documents, questions):
    from lab02.run import count_tokens
    import torch
    from transformers import AutoTokenizer
    from lab05.retrieval import SearchIndex, split_documents
    from lab05.generate import prompt

    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    chunks = split_documents(documents)
    index = SearchIndex(chunks, device)
    local = HERE.parent / ".cache" / "lab04" / "model"
    path = os.getenv("LAB_MODEL") or (local if (local / "tokenizer.json").exists() else MODEL)
    tokenizer = AutoTokenizer.from_pretrained(path)

    # У всех трёх вариантов должен быть один и тот же промпт.
    requests = []
    for q in questions:
        top, scores = index.search(q["question"], K)
        text = prompt(tokenizer, q["question"], [chunks[i] for i in top])
        requests.append(dict(id=q["id"], top=top, scores=scores, prompt=text,
                             prompt_tokens=count_tokens(text)))
    return requests


def parse(raw):
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        return None, None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None
    answer, source = data.get("answer"), data.get("source")
    if type(answer) not in (str, int, float) or not str(answer).strip():
        return None, None
    return str(answer).strip(), source if type(source) is int else None
