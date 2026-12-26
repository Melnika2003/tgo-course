import json
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event, Thread
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import psutil

from lab02.run import count_tokens
from lab06.prepare import CTX_SIZE, parse

URL = "http://127.0.0.1:8090"


@contextmanager
def server(executable, files):
    cmd = [executable, "--model", str(files[0]), "--port", "8090",
           "--ctx-size", str(CTX_SIZE), "--parallel", "1", "--cache-ram", "0"]
    for part in files[1:]:
        cmd.extend(["--shard", str(part)])
    process = subprocess.Popen(cmd)
    try:
        deadline = perf_counter() + 120
        while perf_counter() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server завершился с кодом {process.returncode}")
            try:
                with urlopen(URL + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                pass
            sleep(0.25)
        else:
            raise TimeoutError("Сервер не запустился за 120 секунд")
        yield psutil.Process(process.pid)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def complete(prompt):
    body = dict(prompt=prompt, n_predict=64, temperature=0, stream=True, cache_prompt=False)
    request = Request(URL + "/completion", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    pieces = []
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    with urlopen(request, timeout=180) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            message = json.loads(data)
            if "error" in message:
                raise RuntimeError(message["error"])
            if message.get("content"):
                if not pieces:
                    ttft = perf_counter() - start
                pieces.append(message["content"])
    total = perf_counter() - start
    if not pieces:
        raise RuntimeError("Сервер вернул пустой ответ")
    return started, ttft, total, "".join(pieces)


def benchmark(executable, version, variant, files, requests, journal):
    size = sum(path.stat().st_size for path in files)
    with server(executable, files) as process:
        peak = process.memory_info().rss
        stop = Event()

        def monitor():
            nonlocal peak
            while not stop.wait(0.05):
                try:
                    peak = max(peak, process.memory_info().rss)
                except psutil.NoSuchProcess:
                    return

        thread = Thread(target=monitor)
        thread.start()
        try:
            # Первый вопрос задаём дважды, в статистику пойдёт только второй ответ.
            for i, item in enumerate([requests[0], *requests]):
                row = item.copy()
                started, ttft, total, raw = complete(row.pop("prompt"))
                answer, source = parse(raw)
                row.update(variant=variant, warmup=i == 0, started=started, ttft_sec=ttft,
                           total_sec=total, output_tokens=count_tokens(raw), raw=raw,
                           answer=answer, source=source, server=version, file=files[0].name,
                           file_bytes=size, rss_bytes=peak)
                print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
                print(f"{variant} {i}/{len(requests)}  {total:.2f} с", flush=True)
        finally:
            stop.set()
            thread.join()
