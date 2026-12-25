import csv
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import set_seed

from stage1_data.reviews import DATASET, MODEL, SEED, prompt
from stage2_training.model import load_model, measure

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_LEN = 256
BATCH = 8
LR = 2e-4


def make_adapter():
    set_seed(SEED)
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=TARGETS)
    model = get_peft_model(load_model(), config)
    if model.device.type == "cpu":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    return model


def encode(tok, text, stars):
    ids = prompt(tok, text)
    if len(ids) >= MAX_LEN:
        # В конце отзыва часто есть вывод, оставим и его.
        cut = MAX_LEN // 2
        ids = ids[:cut] + ids[-(MAX_LEN - cut - 1):]
    answer, = tok.encode(str(stars), add_special_tokens=False)
    return ids + [answer]


def make_batches(tok, reviews):
    rows = [encode(tok, text, y) for text, y in reviews]
    rows.sort(key=len)
    batches = [rows[i:i+BATCH] for i in range(0, len(rows), BATCH)]
    random.Random(SEED).shuffle(batches)
    return batches


def batch_loss(model, tok, rows):
    width = max(map(len, rows))
    ids = [[tok.pad_token_id] * (width - len(row)) + row for row in rows]
    inputs = torch.tensor(ids, device=model.device)
    mask = inputs.ne(tok.pad_token_id)
    if model.device.type == "cpu":
        mask = mask[:, None, None, :] & torch.ones(width, width, dtype=torch.bool).tril()
    labels = inputs.clone()
    labels[:, :-1] = -100
    # Цифру предсказывает предпоследняя позиция. Остальные логиты занимают много памяти.
    return model(input_ids=inputs, attention_mask=mask, labels=labels[:, -2:],
                 logits_to_keep=2, use_cache=False).loss


def train(model, tok, batches, out, micro=2):
    if BATCH % micro:
        raise ValueError("Размер микробатча должен делить 8")
    out.mkdir(exist_ok=True, parents=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
    model.train()
    device = model.device.type
    losses = []
    elapsed = peak = 0
    resume = os.getenv("LAB_CHECKPOINT")
    if resume and Path(resume).exists():
        state = torch.load(resume, map_location=device, weights_only=True)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        losses, elapsed, peak = state["losses"], state["seconds"], state["peak"]
        del state
        print("Продолжаю после шага", len(losses))

    start = time.perf_counter()
    with measure(device) as stats, (out / "train_log.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["step", "loss"])
        log.writerows((i, round(loss, 6)) for i, loss in enumerate(losses, 1))
        for step, rows in enumerate(batches[len(losses):], len(losses) + 1):
            optimizer.zero_grad(set_to_none=True)
            total = 0
            for i in range(0, len(rows), micro):
                chunk = rows[i:i+micro]
                loss = batch_loss(model, tok, chunk) * len(chunk) / len(rows)
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(total)
            log.writerow([step, round(total, 6)])
            f.flush()
            if resume and step % 5 == 0:
                tmp = Path(resume).with_suffix(".tmp")
                torch.save({
                    "adapter": get_peft_model_state_dict(model, save_embedding_layers=False),
                    "optimizer": optimizer.state_dict(), "losses": losses,
                    "seconds": elapsed + time.perf_counter() - start,
                    "peak": max(peak, stats.get("peak_memory_gb", 0))
                }, tmp)
                tmp.replace(resume)
            if step == 1 or step % 25 == 0:
                avg = sum(losses[-25:]) / len(losses[-25:])
                print(f"{step}/{len(batches)}   loss {avg:.3f}   {time.perf_counter()-start:.0f} с", flush=True)

    model.peft_config["default"].base_model_name_or_path = MODEL
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, save_embedding_layers=False)
        shutil.copytree(tmp, out / "adapter", dirs_exist_ok=True)
    count, all_params = model.get_nb_trainable_parameters()
    lora = model.peft_config["default"]
    config = {
        "model": MODEL, "dataset": DATASET, "seed": SEED,
        "lora_r": lora.r, "lora_alpha": lora.lora_alpha, "target_modules": TARGETS,
        "trainable_params": count, "total_params": all_params,
        "trainable_pct": 100 * count / all_params, "train_examples": sum(map(len, batches)),
        "epochs": 1, "steps": len(batches), "batch": BATCH, "micro_batch": micro,
        "lr": LR, "max_len": MAX_LEN, "device": device, "dtype": str(model.dtype),
        "train_minutes": (elapsed + stats["seconds"]) / 60,
        "peak_memory_gb": max(peak, stats["peak_memory_gb"])
    }
    (out / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f'Обучение заняло {config["train_minutes"]:.2f} мин, пик памяти {stats["peak_memory_gb"]} ГиБ')
    return losses
