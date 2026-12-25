import torch
from transformers import DynamicCache

from stage1_data.reviews import prompt


def batches(inputs, device):
    budget = 2400 if device == "cpu" else 8192
    batch = []
    for i in sorted(range(len(inputs)), key=lambda j: len(inputs[j])):
        if batch and (len(batch) == 8 or len(inputs[i]) * (len(batch) + 1) > budget):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


@torch.inference_mode()
def predict(model, tok, texts, examples=()):
    inputs = [prompt(tok, text, examples) for text in texts]
    answers = [None] * len(texts)
    prefix = []
    if examples:
        # Пять пар реплик одинаковы. Считаем их один раз для всего теста.
        for a, b in zip(min(inputs), max(inputs)):
            if a != b:
                break
            prefix.append(a)
        prefix = prefix[:-1]
        ids = torch.tensor([prefix], device=model.device)
        cached = model(ids, use_cache=True, logits_to_keep=1).past_key_values.to_legacy_cache()

    done = 0
    for indices in batches(inputs, model.device.type):
        n = len(indices)
        width = max(len(inputs[i]) for i in indices)
        rows = []
        for i in indices:
            padding = [tok.pad_token_id] * (width - len(inputs[i]))
            rows.append(prefix + padding + inputs[i][len(prefix):])
        ids = torch.tensor(rows, device=model.device)
        cache = None
        if prefix:
            cache = DynamicCache((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1))
                                 for k, v in cached)
        result = model.generate(
            input_ids=ids, attention_mask=ids.ne(tok.pad_token_id).long(),
            past_key_values=cache, do_sample=False, max_new_tokens=3,
            pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None,
        )
        raw = tok.batch_decode(result[:, width:], skip_special_tokens=True)
        for i, text in zip(indices, raw):
            answers[i] = text
        done += n
        if done // 100 > (done - n) // 100 or done == len(texts):
            print(f"{done}/{len(texts)}", flush=True)
        del cache

    return answers, sum(map(len, inputs)) / len(inputs)
