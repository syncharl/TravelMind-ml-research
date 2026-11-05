"""Real loopback HTTP requests, single concurrency; no labels required."""

import json
import os
import platform
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import numpy as np
from travelmind_ml.artifacts import write_json, sha256
from travelmind_ml.data import load_profiles


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="travelmind-latency-") as temp:
        env = dict(
            os.environ,
            EVENTS_DB=str(Path(temp) / "events.sqlite"),
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
        )
        log = Path(temp) / "server.log"
        with log.open("w", encoding="utf-8") as output:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "travelmind_ml.service:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--no-access-log",
                ],
                env=env,
                stdout=output,
                stderr=output,
            )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
                for _ in range(120):
                    if proc.poll() is not None:
                        raise RuntimeError(log.read_text(encoding="utf-8")[-3000:])
                    try:
                        health = client.get("/health")
                        if health.status_code == 200:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Startup timeout")
                profiles = list(load_profiles("data/benchmark/profiles.csv").values())
                elapsed = []
                for i in range(110):
                    start = time.perf_counter()
                    response = client.post(
                        "/v1/recommend",
                        json={"profile": profiles[i % len(profiles)].model_dump(), "top_k": 10},
                    )
                    response.raise_for_status()
                    if i >= 10:
                        elapsed.append((time.perf_counter() - start) * 1000)
                report = {
                    "requests": 100,
                    "warmup": 10,
                    "concurrency": 1,
                    "device": "cpu",
                    "platform": platform.system(),
                    "architecture": platform.machine(),
                    "python": platform.python_version(),
                    "poi_count": health.json()["poi_count"],
                    "dataset_sha256": sha256("data/final/pois.csv"),
                    "p50_ms": float(np.percentile(elapsed, 50)),
                    "p95_ms": float(np.percentile(elapsed, 95)),
                    "min_ms": min(elapsed),
                    "max_ms": max(elapsed),
                    "includes": ["HTTP", "query embedding", "ranking", "SQLite run persistence"],
                }
                if platform.system() == "Darwin":
                    report["cpu"] = subprocess.check_output(
                        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                    ).strip()
                report["targets_passed"] = report["p50_ms"] <= 200 and report["p95_ms"] <= 500
                write_json("reports/latency.json", report)
                print(json.dumps(report, indent=2))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
