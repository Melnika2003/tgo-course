import time
from contextlib import contextmanager
from threading import Event, Thread

import psutil
import torch
from transformers import AutoModelForCausalLM

from stage1_data.reviews import MODEL, model_path


def load_model():
    device = "cpu"
    dtype = torch.float32
    if torch.cuda.is_available():
        device = "cuda"
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    base = AutoModelForCausalLM.from_pretrained(model_path(), dtype=dtype)
    base.name_or_path = MODEL
    base.config._name_or_path = MODEL
    return base.to(device)


@contextmanager
def measure(device):
    stats = {}
    process = psutil.Process()
    stop = Event()
    peak = 0

    def sample():
        nonlocal peak
        while not stop.is_set():
            used = (torch.mps.current_allocated_memory() if device == "mps"
                    else process.memory_info().rss)
            peak = max(peak, used)
            stats["peak_memory_gb"] = round(peak / 1024**3, 3)
            stop.wait(0.05)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    else:
        thread = Thread(target=sample, daemon=True)
        thread.start()
    start = time.perf_counter()
    try:
        yield stats
    finally:
        if device == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
        else:
            if device == "mps":
                torch.mps.synchronize()
            stop.set()
            thread.join()
        stats["seconds"] = time.perf_counter() - start
        stats["peak_memory_gb"] = round(peak / 1024**3, 3)
