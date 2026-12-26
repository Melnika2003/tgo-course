import json
import os
import re
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
PLAIN = (
    'Ответь на вопрос по материалам курса кратко, без объяснений. '
    'Верни одну строку JSON вида {"answer": "ответ", "source": null}. '
    'Если не знаешь ответ, верни {"answer": "нет данных", "source": null}.'
)
RAG = (
    'Ответь кратко только по приведённым фрагментам. Проверь, что ответ относится '
    'именно к тому, о чём спрашивают. Выпиши название, термин или число с единицами измерения. '
    'Не используй формулы, LaTeX и Markdown. Укажи номер фрагмента. '
    'Верни одну строку JSON вида {"answer": "ответ", "source": 1}. '
    'Если ответа в тексте нет, верни {"answer": "нет данных", "source": null}.'
)


def parse(raw):
    # Берём первый блок в фигурных скобках, как в проверке курса.
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        return "", None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return "", None
    answer = data.get("answer")
    if type(answer) not in (str, int, float):
        return "", None
    source = data.get("source")
    if isinstance(source, str) and source.strip().isdecimal():
        source = int(source)
    return str(answer).strip(), source if type(source) is int else None


def prompt(tokenizer, question, fragments, first_number=1):
    user = question
    if fragments:
        parts = [f"[{i}] {c['heading']}\n{c['text']}" for i, c in enumerate(fragments, first_number)]
        user = "\n\n".join(parts) + "\n\nВопрос: " + question
    messages = [
        {"role": "system", "content": RAG if fragments else PLAIN},
        {"role": "user", "content": user},
    ]
    return tokenizer.apply_chat_template(messages, enable_thinking=False,
                                         add_generation_prompt=True, tokenize=False)


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


class Generator:
    def __init__(self, device):
        local = Path(__file__).resolve().parents[1] / ".cache" / "lab04" / "model"
        path = os.getenv("LAB_MODEL") or (local if (local / "model.safetensors").exists() else MODEL)
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()

    @torch.inference_mode()
    def generate(self, requests):
        start = perf_counter()
        tok = self.tokenizer
        prompts = [prompt(tok, *request) for request in requests]
        lengths = [count_tokens(tok, p) for p in prompts]
        answers = [""] * len(prompts)
        # Соседние по длине запросы требуют меньше паддинга.
        order = sorted(range(len(prompts)), key=lengths.__getitem__)
        done = 0
        budget = 1800 if self.model.device.type == "cpu" else 8192
        while done < len(order):
            batch = order[done:done + 8]
            while len(batch) > 1 and len(batch) * lengths[batch[-1]] > budget:
                batch.pop()
            inputs = tok([prompts[i] for i in batch], padding=True, add_special_tokens=False,
                         return_tensors="pt").to(self.model.device)
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=64, pad_token_id=tok.pad_token_id,
                temperature=None, top_p=None, top_k=None,
            )
            new_tokens = output[:, inputs.input_ids.shape[1]:]
            for i, text in zip(batch, tok.batch_decode(new_tokens, skip_special_tokens=True)):
                answers[i] = text
                if log := os.getenv("LAB_LOG"):
                    with open(log, "a", encoding="utf-8") as file:
                        print(json.dumps([prompts[i], text], ensure_ascii=False), file=file)
            done += len(batch)
            print(f"{done}/{len(order)}", flush=True)
        return answers, sum(lengths), perf_counter() - start
