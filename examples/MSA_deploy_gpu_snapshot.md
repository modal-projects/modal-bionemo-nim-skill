# Deploy the MSA-Search NIM on Modal with GPU memory snapshots

The [MSA-Search](https://docs.nvidia.com/nim/bionemo/msa-search/latest/overview.html)
(ColabFold) NIM finds multiple sequence alignments for a query protein — the
evolutionary context that downstream folders like OpenFold3 consume. NVIDIA
ships it as a [BioNeMo NIM](https://docs.nvidia.com/nim/) container, which we run
on Modal: pull from NVIDIA's private registry, serve the built-in HTTP API on
port `8000` with [`@modal.web_server`](https://modal.com/docs/guide/webhooks#non-asgi-web-servers),
and capture a [GPU memory snapshot](https://modal.com/docs/guide/memory-snapshot)
after the databases load so cold starts restore in seconds.

To run it:

```shell
modal deploy MSA_deploy_gpu_snapshot.py    # persistent app
python MSA_deploy_gpu_snapshot.py          # smoke test deployed URL
modal run MSA_deploy_gpu_snapshot.py       # ephemeral app + smoke test

modal app logs msa-search-nim-gpu-snapshot -f
modal app stop -y msa-search-nim-gpu-snapshot
```

This example follows the same structure as the
[OpenFold3 deployment](./OF3_deploy_gpu_snapshot.md). Two things are
MSA-Search–specific: it selects a small **database profile** via the
`NIM_MODEL_PROFILE` env var (PDB70-only, ~100 MB, instead of the multi-hundred-GB
default), and its response is a set of alignments rather than structures.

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

## Configure the NIM and pick a database profile

The `NIM_MODEL_PROFILE` hash selects which alignment databases the container
loads. Here we use the PDB70-only profile so the cache stays tiny and startup is
fast. Discover available profile hashes by running
[`list-model-profiles`](https://docs.nvidia.com/nim/bionemo/msa-search/latest/database-selection.html)
inside the image. MSA-Search is pinned to the `:2` image tag and requested a
single L40S here.

```python
APP_NAME = "msa-search-nim-gpu-snapshot"
NIM_IMAGE = "nvcr.io/nim/colabfold/msa-search:2"
NIM_PORT = 8000
GPU = "L40S:1"

# databases:pdb70 — list-model-profiles hash for nvcr.io/nim/colabfold/msa-search:2
NIM_MODEL_PROFILE = (
    "3087b7ea46d601200c1f90c9246a7aa344e487056286497515900b0924d7853a"
)

MINUTES = 60

_NIM_START_SCRIPT = "/opt/nim/start_server.sh"
_READY_URL = f"http://127.0.0.1:{NIM_PORT}/v1/health/ready"
```

## Build the image and cache volume

The profile hash is passed into the container as an environment variable. The
selected databases are cached on a [Volume](https://modal.com/docs/guide/volumes)
mounted at `/opt/nim/.cache`. Image pulls use the `nvcr-ngc`
[Secret](https://modal.com/docs/guide/secrets) (see the
[OpenFold3 example](./OF3_deploy_gpu_snapshot.md) for setup).

```python
nim_cache_vol = modal.Volume.from_name("msa-search-nim-cache-pdb70", create_if_missing=True)

nim_image = (
    modal.Image.from_registry(
        NIM_IMAGE,
        secret=modal.Secret.from_name("nvcr-ngc"),
    )
    .entrypoint([])
    .env({"NIM_MODEL_PROFILE": NIM_MODEL_PROFILE})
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
class MsaSearchNimServer:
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

A single query sequence — the PDB70 quick test from the
[database-selection guide](https://docs.nvidia.com/nim/bionemo/msa-search/latest/database-selection.html).

```python
def smoke_payload() -> dict[str, Any]:
    """PDB70 quick-test predict from database-selection.html custom-database example."""
    return {
        "sequence": "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH",
    }
```

## Drive the deployed endpoint

MSA-Search returns alignments grouped by database. The helper below summarizes
the line/char counts per database/format, then the smoke test saves the full
JSON response.

```python
def _summarize_alignments(data: dict[str, Any]) -> None:
    alignments = data.get("alignments") or {}
    print(f"Response keys: {list(data.keys())}")
    print("Alignments by database:")
    for db, formats in alignments.items():
        print(f"  {db}")
        for _fmt, alignment_obj in formats.items():
            aln = alignment_obj.get("alignment") or ""
            fmt_name = alignment_obj.get("format")
            print(
                f"    {fmt_name}: {len(aln.splitlines())} lines, "
                f"{len(aln)} chars"
            )


async def _run_smoke(url: str, ready_deadline_sec: int = 45 * MINUTES) -> None:
    """Poll /v1/health/ready, then POST PDB70-only smoke predict."""
    import asyncio
    import json

    import aiohttp

    payload = smoke_payload()
    poll_sleep_sec = 10
    short_timeout = aiohttp.ClientTimeout(total=15, connect=10)
    ready_path = "/v1/health/ready"
    predict_path = "/biology/colabfold/msa-search/predict"

    print(f"MSA Search NIM URL: {url}")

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

        print(f"POST {predict_path} (PDB70-only smoke)...")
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
                _summarize_alignments(data)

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
    url = MsaSearchNimServer().serve.get_web_url()
    await _run_smoke(url, ready_deadline_sec=ready_deadline_sec)


if __name__ == "__main__":
    import asyncio

    DeployedMsaSearchNimServer = modal.Cls.from_name(APP_NAME, "MsaSearchNimServer")
    server = DeployedMsaSearchNimServer()

    try:
        print("calling MSA Search NIM inference server")
        asyncio.run(_run_smoke(server.serve.get_web_url()))
    except modal.exception.NotFoundError as e:
        raise RuntimeError(
            f"To use GPU snapshots, deploy first with modal deploy {__file__}"
        ) from e
```
