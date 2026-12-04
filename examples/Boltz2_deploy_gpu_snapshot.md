# Deploy the Boltz-2 NIM on Modal with GPU memory snapshots

[Boltz-2](https://docs.nvidia.com/nim/bionemo/boltz2/latest/getting-started.html)
is an open biomolecular structure-and-affinity model, packaged by NVIDIA as a
[BioNeMo NIM](https://docs.nvidia.com/nim/) container. This example runs that
container on Modal: we pull the image from NVIDIA's private registry, serve its
built-in HTTP API on port `8000` with [`@modal.web_server`](https://modal.com/docs/guide/webhooks#non-asgi-web-servers),
and capture a [GPU memory snapshot](https://modal.com/docs/guide/memory-snapshot)
once the model has loaded so cold starts restore from a warm GPU state in
seconds.

To run it:

```shell
modal deploy Boltz2_deploy_gpu_snapshot.py    # persistent app
python Boltz2_deploy_gpu_snapshot.py          # smoke test deployed URL
modal run Boltz2_deploy_gpu_snapshot.py       # ephemeral app + smoke test

modal app logs boltz2-nim-gpu-snapshot -f
modal app stop -y boltz2-nim-gpu-snapshot
```

This example follows the same structure as the
[OpenFold3 deployment](./OF3_deploy_gpu_snapshot.md); see that file for a
fuller walkthrough of the shared NIM-on-Modal pattern. The only meaningful
differences are the image name, the predict route, and the smoke payload.

## Setup

```python
from __future__ import annotations

import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

import modal
```

## Configure the NIM

Boltz-2 ships as `nvcr.io/nim/mit/boltz2:latest` and serves on port `8000`.
A single L40S is enough for the short smoke-test sequence.

```python
APP_NAME = "boltz2-nim-gpu-snapshot"
NIM_IMAGE = "nvcr.io/nim/mit/boltz2:latest"
NIM_PORT = 8000
GPU = "L40S"

MINUTES = 60

_NIM_START_SCRIPT = "/opt/nim/start_server.sh"
_READY_URL = f"http://127.0.0.1:{NIM_PORT}/v1/health/ready"
```

## Build the image and cache volume

The image is pulled from NGC using the `nvcr-ngc` [Secret](https://modal.com/docs/guide/secrets)
(see the [OpenFold3 example](./OF3_deploy_gpu_snapshot.md) for how to
create it). Model weights are cached on a [Volume](https://modal.com/docs/guide/volumes)
mounted at `/opt/nim/.cache`.

```python
nim_cache_vol = modal.Volume.from_name("boltz2-nim-cache", create_if_missing=True)

nim_image = (
    modal.Image.from_registry(
        NIM_IMAGE,
        secret=modal.Secret.from_name("nvcr-ngc"),
    )
    .entrypoint([])
    .env({"TORCHINDUCTOR_COMPILE_THREADS": "1"})
)

app = modal.App(APP_NAME)
```

## Launch and health-check helpers

These probe for the in-container launcher and block until the NIM's
`/v1/health/ready` returns `200`.

```python
def _nim_launch_cmd() -> list[str]:
    import os
    import shutil

    if os.path.isfile(_NIM_START_SCRIPT):
        return ["/bin/bash", _NIM_START_SCRIPT]
    if w := shutil.which("nim-serve"):
        return [w, "--host", "0.0.0.0", "--port", str(NIM_PORT)]
    if shutil.which("nim"):
        return ["nim", "serve", "--host", "0.0.0.0", "--port", str(NIM_PORT)]
    raise RuntimeError(
        f"No NIM launcher found (missing {_NIM_START_SCRIPT}, nim-serve, and nim)."
    )


def _check_running(proc: subprocess.Popen[bytes]) -> None:
    if (rc := proc.poll()) is not None:
        raise subprocess.CalledProcessError(rc, cmd=proc.args)


def _wait_nim_ready(
    proc: subprocess.Popen[bytes],
    timeout: int = 45 * MINUTES,
    poll_sleep_sec: int = 5,
) -> None:
    """Block until NIM /v1/health/ready returns 200 on localhost."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        _check_running(proc)
        try:
            with urllib.request.urlopen(_READY_URL, timeout=10) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(poll_sleep_sec)
    raise TimeoutError(f"{_READY_URL} did not return 200 within {timeout}s")
```

## Serve the NIM with GPU memory snapshots

The lifecycle hooks start the NIM and wait for it to load *before* the snapshot
is captured (`snap=True`), re-verify readiness *after* a restore (`snap=False`),
and `@modal.web_server` publishes the already-serving port.

```python
@app.cls(
    image=nim_image,
    gpu=GPU,
    memory=65536,
    timeout=45 * MINUTES,
    scaledown_window=15 * MINUTES,
    max_containers=1,
    volumes={"/opt/nim/.cache": nim_cache_vol},
    secrets=[modal.Secret.from_name("nvcr-ngc")],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=10)
class Boltz2NimServer:
    @modal.enter(snap=True)
    def startup(self):
        """Start NIM, wait until ready, then snapshot."""
        cmd = _nim_launch_cmd()
        print("Starting:", cmd, flush=True)
        self.nim_proc = subprocess.Popen(cmd)
        _wait_nim_ready(self.nim_proc)
        print("NIM ready; capturing GPU memory snapshot.", flush=True)

    @modal.enter(snap=False)
    def after_restore(self):
        """After snapshot restore, confirm NIM is still serving."""
        _wait_nim_ready(self.nim_proc, timeout=45 * MINUTES)

    @modal.web_server(port=NIM_PORT, startup_timeout=45 * MINUTES)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        self.nim_proc.terminate()
```

## A smoke-test payload

A single protein chain — the exact payload from the
[build.nvidia.com Boltz-2 deploy page](https://build.nvidia.com/mit/boltz2/deploy).

```python
def smoke_payload() -> dict[str, Any]:
    """Exact payload from build.nvidia.com/mit/boltz2/deploy (boltz2.py example_input)."""
    sequence = "MTEYKLVVVGACGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVID"
    return {
        "polymers": [
            {
                "id": "A",
                "molecule_type": "protein",
                "sequence": sequence,
            }
        ],
    }
```

## Drive the deployed endpoint

Poll the public `/v1/health/ready`, then POST to Boltz-2's predict route and
save the full JSON response.

```python
async def _run_smoke(url: str, ready_deadline_sec: int = 45 * MINUTES) -> None:
    """Poll /v1/health/ready, then POST build.nvidia.com deploy smoke predict."""
    import asyncio
    import json

    import aiohttp

    payload = smoke_payload()
    poll_sleep_sec = 10
    short_timeout = aiohttp.ClientTimeout(total=15, connect=10)
    ready_path = "/v1/health/ready"
    predict_path = "/biology/mit/boltz2/predict"

    print(f"Boltz-2 NIM URL: {url}")

    async with aiohttp.ClientSession(base_url=url) as session:
        print(
            f"Waiting up to {ready_deadline_sec}s for "
            f"{ready_path} -> 200 (503 = still loading)..."
        )
        deadline = time.monotonic() + ready_deadline_sec
        while time.monotonic() < deadline:
            try:
                async with session.get(ready_path, timeout=short_timeout) as resp:
                    print(f"GET {ready_path} -> {resp.status}")
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError) as e:
                print(f"GET {ready_path} retry ({type(e).__name__}): {e}")
            await asyncio.sleep(poll_sleep_sec)
        else:
            raise TimeoutError(
                f"{ready_path} did not return 200 within {ready_deadline_sec}s"
            )

        print(f"POST {predict_path} (build.nvidia.com deploy smoke)...")
        async with session.post(
            predict_path,
            json=payload,
            headers={"accept": "application/json", "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=45 * MINUTES),
        ) as resp:
            text = await resp.text()
            resp.raise_for_status()
            try:
                data = json.loads(text)
                structures = data.get("structures") or []
                confidence = (data.get("confidence_scores") or [None])[0]
                fmt = structures[0].get("format") if structures else None
                print(
                    f"Predict succeeded: {len(structures)} structure(s), "
                    f"format={fmt}, confidence={confidence}"
                )
                if structures:
                    preview = (structures[0].get("structure") or "")[:500]
                    print(f"Structure (first 500 chars): {preview}...")

                from pathlib import Path

                out_dir = Path(__file__).resolve().parent / "smoke_outputs"
                out_dir.mkdir(parents=True, exist_ok=True)
                response_path = out_dir / f"{APP_NAME}_response.json"
                response_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                print(f"Saved full response: {response_path}")
            except json.JSONDecodeError:
                print(text[:8000])
```

## Entrypoints

`modal run` smoke-tests an ephemeral app (no snapshots); running with `python`
attaches to the deployed app to exercise the snapshot-restore path.

```python
@app.local_entrypoint()
async def test(ready_deadline_sec: int = 45 * MINUTES):
    """Smoke test via ephemeral app (``modal run``). Snapshots are disabled."""
    url = Boltz2NimServer().serve.get_web_url()
    await _run_smoke(url, ready_deadline_sec=ready_deadline_sec)


if __name__ == "__main__":
    import asyncio

    DeployedBoltz2NimServer = modal.Cls.from_name(APP_NAME, "Boltz2NimServer")
    server = DeployedBoltz2NimServer()

    try:
        print("calling Boltz-2 NIM inference server")
        asyncio.run(_run_smoke(server.serve.get_web_url()))
    except modal.exception.NotFoundError as e:
        raise RuntimeError(
            f"To use GPU snapshots, deploy first with modal deploy {__file__}"
        ) from e
```
