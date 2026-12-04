# Deploy the GenMol NIM on Modal with GPU memory snapshots

[GenMol](https://docs.nvidia.com/nim/bionemo/genmol/latest/getting-started.html)
is NVIDIA's generative model for small molecules (it produces drug-like
molecules from SAFE/SMILES fragments), packaged as a
[BioNeMo NIM](https://docs.nvidia.com/nim/) container. This example runs it on
Modal: pull from NVIDIA's private registry, serve the built-in HTTP API on port
`8000` with [`@modal.web_server`](https://modal.com/docs/guide/webhooks#non-asgi-web-servers),
and capture a [GPU memory snapshot](https://modal.com/docs/guide/memory-snapshot)
after the model loads so cold starts restore in seconds.

To run it:

```shell
modal deploy GenMol_deploy_gpu_snapshot.py    # persistent app
python GenMol_deploy_gpu_snapshot.py          # smoke test deployed URL
modal run GenMol_deploy_gpu_snapshot.py       # ephemeral app + smoke test

modal app logs genmol-nim-gpu-snapshot -f
modal app stop -y genmol-nim-gpu-snapshot
```

This example follows the same structure as the
[OpenFold3 deployment](./OF3_deploy_gpu_snapshot.md). GenMol-specific
details: it sets `NIM_HTTP_API_PORT`/`NVIDIA_VISIBLE_DEVICES` in the image env,
and it serves a `/generate` route (not a `/predict` one).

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

GenMol ships as `nvcr.io/nim/nvidia/genmol:latest` and serves on port `8000`.

```python
APP_NAME = "genmol-nim-gpu-snapshot"
NIM_IMAGE = "nvcr.io/nim/nvidia/genmol:latest"
NIM_PORT = 8000
GPU = "L40S"

MINUTES = 60

_NIM_START_SCRIPT = "/opt/nim/start_server.sh"
_READY_URL = f"http://127.0.0.1:{NIM_PORT}/v1/health/ready"
```

## Build the image and cache volume

GenMol reads its HTTP port and visible GPU from environment variables, so we set
both in the image. Image pulls use the `nvcr-ngc`
[Secret](https://modal.com/docs/guide/secrets) (see the
[OpenFold3 example](./OF3_deploy_gpu_snapshot.md) for setup), and weights
are cached on a [Volume](https://modal.com/docs/guide/volumes) at
`/opt/nim/.cache`.

```python
nim_cache_vol = modal.Volume.from_name("genmol-nim-cache", create_if_missing=True)

nim_image = (
    modal.Image.from_registry(
        NIM_IMAGE,
        secret=modal.Secret.from_name("nvcr-ngc"),
    )
    .entrypoint([])
    .env(
        {
            "NIM_HTTP_API_PORT": str(NIM_PORT),
            "NVIDIA_VISIBLE_DEVICES": "0",
        }
    )
)

app = modal.App(APP_NAME)
```

## Launch and health-check helpers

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
class GenMolNimServer:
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

A SAFE-notation fragment with a generation gap, asking for 5 molecules scored by
QED. Note the build.nvidia.com deploy templates return `400` on GenMol 2.0; this
payload follows the `endpoints.html` example instead.

```python
def smoke_payload() -> dict[str, Any]:
    """Smoke payload for GenMol 2.0+ on ``nvcr.io/nim/nvidia/genmol:latest``.

    build.nvidia deploy/getting-started SAFE templates return 400 on GenMol 2.0.0;
    this follows the endpoints.html example instead.
    """
    return {
        "smiles": "[C@H]1O[C@@H](CO)[C@H](O)[C@@H]1O.[*{15-15}]",
        "num_molecules": 5,
        "temperature": 1.0,
        "noise": 1.0,
        "scoring": "QED",
    }
```

## Drive the deployed endpoint

GenMol responds with a list of generated molecules and scores. The helper
summarizes the first few, then the smoke test saves the full JSON response.

```python
def _summarize_generate(data: dict[str, Any]) -> None:
    print(f"Response keys: {list(data.keys())}")
    print(f"status: {data.get('status')}")
    molecules = data.get("molecules") or []
    print(f"molecules: {len(molecules)}")
    for i, mol in enumerate(molecules[:3]):
        print(f"  [{i}] score={mol.get('score')} smiles={mol.get('smiles')}")
    if len(molecules) > 3:
        print(f"  ... and {len(molecules) - 3} more")


async def _run_smoke(url: str, ready_deadline_sec: int = 45 * MINUTES) -> None:
    """Poll /v1/health/ready, then POST build.nvidia.com deploy smoke /generate."""
    import asyncio
    import json

    import aiohttp

    payload = smoke_payload()
    poll_sleep_sec = 10
    short_timeout = aiohttp.ClientTimeout(total=15, connect=10)
    ready_path = "/v1/health/ready"
    generate_path = "/generate"

    print(f"GenMol NIM URL: {url}")

    async with aiohttp.ClientSession(base_url=url) as session:
        print(
            f"Waiting up to {ready_deadline_sec}s for "
            f"{ready_path} -> 200 (503 = still loading)..."
        )
        deadline = time.monotonic() + ready_deadline_sec
        while time.monotonic() < deadline:
            try:
                async with session.get(ready_path, timeout=short_timeout) as resp:
                    body = await resp.text()
                    print(f"GET {ready_path} -> {resp.status} ({body[:40]!r})")
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError) as e:
                print(f"GET {ready_path} retry ({type(e).__name__}): {e}")
            await asyncio.sleep(poll_sleep_sec)
        else:
            raise TimeoutError(
                f"{ready_path} did not return 200 within {ready_deadline_sec}s"
            )

        print(f"POST {generate_path} (endpoints.html smoke; build.nvidia SAFE template fails on v2)...")
        async with session.post(
            generate_path,
            json=payload,
            headers={"accept": "application/json", "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=45 * MINUTES),
        ) as resp:
            text = await resp.text()
            if resp.status != 200:
                print(f"POST {generate_path} -> {resp.status}: {text[:2000]}")
            resp.raise_for_status()
            try:
                data = json.loads(text)
                _summarize_generate(data)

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

```python
@app.local_entrypoint()
async def test(ready_deadline_sec: int = 45 * MINUTES):
    """Smoke test via ephemeral app (``modal run``). Snapshots are disabled."""
    url = GenMolNimServer().serve.get_web_url()
    await _run_smoke(url, ready_deadline_sec=ready_deadline_sec)


if __name__ == "__main__":
    import asyncio

    DeployedGenMolNimServer = modal.Cls.from_name(APP_NAME, "GenMolNimServer")
    server = DeployedGenMolNimServer()

    try:
        print("calling GenMol NIM inference server")
        asyncio.run(_run_smoke(server.serve.get_web_url()))
    except modal.exception.NotFoundError as e:
        raise RuntimeError(
            f"To use GPU snapshots, deploy first with modal deploy {__file__}"
        ) from e
```
