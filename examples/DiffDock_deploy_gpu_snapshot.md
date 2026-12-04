# Deploy the DiffDock NIM on Modal with GPU memory snapshots

[DiffDock](https://docs.nvidia.com/nim/bionemo/diffdock/latest/overview.html)
is NVIDIA's diffusion-based molecular **docking** model — it predicts how a
small-molecule ligand binds to a protein receptor — packaged as a
[BioNeMo NIM](https://docs.nvidia.com/nim/) container. This example runs it on
Modal: pull the image from NVIDIA's private registry, serve its built-in HTTP
API on port `8000` with [`@modal.web_server`](https://modal.com/docs/guide/webhooks#non-asgi-web-servers),
and capture a [GPU memory snapshot](https://modal.com/docs/guide/memory-snapshot)
after the model loads so cold starts restore in seconds.

To run it:

```shell
modal deploy DiffDock_deploy_gpu_snapshot.py    # persistent app
python DiffDock_deploy_gpu_snapshot.py          # smoke test deployed URL
modal run DiffDock_deploy_gpu_snapshot.py       # ephemeral app + smoke test

modal app logs diffdock-nim-gpu-snapshot -f
modal app stop -y diffdock-nim-gpu-snapshot
```

This example follows the same structure as the
[OpenFold3 deployment](./OF3_deploy_gpu_snapshot.md). Two DiffDock-specific
differences are worth calling out up front, because they bite if you copy the
other examples verbatim:

1. **Pinned tag + `add_python`.** DiffDock is pinned to `2.2.0` (not `:latest`),
   and that image does **not** expose `python` on `PATH`. `from_registry` runs a
   small agent inside the image and will fail the build with *"We were unable to
   determine the version of Python installed in the Image"* unless you pass
   `add_python="3.11"`. The NIM still serves from its own bundled environment;
   the added interpreter is only for the Modal harness.
2. **Route + ligand types.** The docking route is
   `/molecular-docking/diffdock/generate` (no `/v1/` prefix), and SMILES ligands
   use `ligand_file_type="txt"` — **not** `"smiles"`.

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

DiffDock ships as `nvcr.io/nim/mit/diffdock:2.2.0` and serves on port `8000`.
It needs ≥24 GB VRAM, so a single `L40S` (48 GB) is plenty.

```python
APP_NAME = "diffdock-nim-gpu-snapshot"
NIM_IMAGE = "nvcr.io/nim/mit/diffdock:2.2.0"
NIM_PORT = 8000
GPU = "L40S"

MINUTES = 60

_NIM_START_SCRIPT = "/opt/nim/start_server.sh"
_READY_URL = f"http://127.0.0.1:{NIM_PORT}/v1/health/ready"
```

## Build the image and cache volume

The image is pulled from NGC using a [Secret](https://modal.com/docs/guide/secrets)
with the registry credentials (see the [OpenFold3 example](./OF3_deploy_gpu_snapshot.md)
for how to create one; reuse an existing `ngc-secret`/`nvcr-ngc` if you have it).
Note `add_python="3.11"` — without it the build fails on this pinned image.
Weights are cached on a [Volume](https://modal.com/docs/guide/volumes) at
`/opt/nim/.cache`.

```python
nim_cache_vol = modal.Volume.from_name("diffdock-nim-cache", create_if_missing=True)

nim_image = (
    modal.Image.from_registry(
        NIM_IMAGE,
        secret=modal.Secret.from_name("ngc-secret"),
        # diffdock:2.2.0 doesn't expose `python` on PATH; add an interpreter for
        # the Modal harness (the NIM serves via its own bundled environment).
        add_python="3.11",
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

Same lifecycle hooks as the other examples: start and fully load the NIM under
`@modal.enter(snap=True)` so the snapshot captures a warm GPU, re-verify under
`snap=False` after a restore, and publish the already-serving port with
`@modal.web_server`. DiffDock's docker reference asks for `--shm-size=2G`; if you
hit shared-memory errors during docking, raise `memory=` (Modal sizes
`/dev/shm` relative to it) or move to a larger instance.

```python
@app.cls(
    image=nim_image,
    gpu=GPU,
    memory=65536,
    timeout=45 * MINUTES,
    scaledown_window=15 * MINUTES,
    max_containers=1,
    volumes={"/opt/nim/.cache": nim_cache_vol},
    secrets=[modal.Secret.from_name("ngc-secret")],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=4)
class DiffDockNimServer:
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

A tiny self-contained docking request: a 3-residue peptide receptor (ATOM
records only) plus aspirin as a SMILES ligand. The receptor must be **ATOM
records only** — strip headers, waters, and `HETATM` before sending a real PDB.

```python
def smoke_payload() -> dict[str, Any]:
    """Tiny self-contained docking request: a 3-residue peptide + aspirin."""
    protein = (
        "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1      13.149   6.250  -5.180  1.00  0.00           C\n"
        "ATOM      4  O   ALA A   1      13.656   7.351  -5.394  1.00  0.00           O\n"
        "ATOM      5  CB  ALA A   1      11.281   4.732  -4.518  1.00  0.00           C\n"
        "ATOM      6  N   GLY A   2      13.872   5.149  -4.967  1.00  0.00           N\n"
        "ATOM      7  CA  GLY A   2      15.323   5.166  -4.962  1.00  0.00           C\n"
        "ATOM      8  C   GLY A   2      15.890   5.247  -6.367  1.00  0.00           C\n"
        "ATOM      9  O   GLY A   2      16.985   5.769  -6.563  1.00  0.00           O\n"
        "ATOM     10  N   SER A   3      15.150   4.737  -7.346  1.00  0.00           N\n"
        "ATOM     11  CA  SER A   3      15.587   4.751  -8.738  1.00  0.00           C\n"
        "ATOM     12  C   SER A   3      15.700   6.176  -9.262  1.00  0.00           C\n"
        "ATOM     13  O   SER A   3      16.564   6.456 -10.094  1.00  0.00           O\n"
        "ATOM     14  CB  SER A   3      14.616   3.939  -9.601  1.00  0.00           C\n"
        "ATOM     15  OG  SER A   3      14.998   3.953 -10.967  1.00  0.00           O\n"
    )
    return {
        "protein": protein,
        "ligand": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "ligand_file_type": "txt",  # "txt" for SMILES — NOT "smiles"
        "num_poses": 5,
        "time_divisions": 20,
        "steps": 18,
        "save_trajectory": False,
    }
```

## Drive the deployed endpoint

Poll the public `/v1/health/ready` (a `503`, or a connection/read timeout while
the snapshot is still building, means it is still loading), then POST to the
docking route. The response carries parallel ranked lists: `ligand_positions`
(SDF strings) and `position_confidence`, where index `0` is the best pose.

```python
async def _run_smoke(url: str, ready_deadline_sec: int = 45 * MINUTES) -> None:
    """Poll /v1/health/ready, then POST a tiny docking request."""
    import asyncio
    import json

    import aiohttp

    payload = smoke_payload()
    poll_sleep_sec = 10
    short_timeout = aiohttp.ClientTimeout(total=15, connect=10)
    ready_path = "/v1/health/ready"
    generate_path = "/molecular-docking/diffdock/generate"

    print(f"DiffDock NIM URL: {url}")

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

        print(f"POST {generate_path} (aspirin smoke dock)...")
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
                confs = data.get("position_confidence") or []
                poses = data.get("ligand_positions") or []
                print(
                    f"Dock succeeded: {len(poses)} pose(s); "
                    f"best confidence={confs[0] if confs else None}"
                )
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
    url = DiffDockNimServer().serve.get_web_url()
    await _run_smoke(url, ready_deadline_sec=ready_deadline_sec)


if __name__ == "__main__":
    import asyncio

    DeployedDiffDockNimServer = modal.Cls.from_name(APP_NAME, "DiffDockNimServer")
    server = DeployedDiffDockNimServer()

    try:
        print("calling DiffDock NIM inference server")
        asyncio.run(_run_smoke(server.serve.get_web_url()))
    except modal.exception.NotFoundError as e:
        raise RuntimeError(
            f"To use GPU snapshots, deploy first with modal deploy {__file__}"
        ) from e
```
