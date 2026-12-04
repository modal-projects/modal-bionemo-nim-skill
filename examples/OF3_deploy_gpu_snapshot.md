# Deploy the OpenFold3 NIM on Modal with GPU memory snapshots

NVIDIA's [BioNeMo NIMs](https://docs.nvidia.com/nim/) ship as self-contained
inference containers: each image bundles an HTTP server, the model weights
loader, and a `/v1/health/ready` endpoint. That makes them a natural fit for
Modal — we run the container as-is, let it serve on its own port, and expose
that port to the internet with [`@modal.web_server`](https://modal.com/docs/guide/webhooks#non-asgi-web-servers).

This example deploys the [OpenFold3](https://docs.nvidia.com/nim/bionemo/openfold3/latest/overview.html)
biomolecular structure prediction NIM with **GPU memory snapshots**: after the
NIM finishes loading weights onto the GPU we capture a snapshot, so subsequent
cold starts restore from that snapshot in seconds instead of re-downloading and
re-loading the model.

To run it:

```shell
# deploy the persistent app (snapshots are only created for deployed apps)
modal deploy OF3_deploy_gpu_snapshot.py

# smoke test against the deployed URL (reuses the running GPU worker)
python OF3_deploy_gpu_snapshot.py

# or spin up an ephemeral app + smoke test in one shot (snapshots disabled)
modal run OF3_deploy_gpu_snapshot.py

# monitor / stop
modal app logs openfold3-nim-gpu-snapshot -f
modal app stop -y openfold3-nim-gpu-snapshot
```

## Setup

The only hard dependency for the deploy itself is `modal`. The smoke-test
helpers use `aiohttp`, and the in-container readiness probe uses the standard
library's `urllib`.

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

Every NIM deployment comes down to a handful of constants: which image to pull,
which port the server listens on, and which GPU to schedule. OpenFold3 serves on
port `8000` and runs comfortably on a single [L40S](https://modal.com/docs/guide/gpu)
for the short sequences used here; bump to an 80 GB GPU (`A100-80GB`, `H100`)
for sequences over ~1800 residues.

```python
APP_NAME = "openfold3-nim-gpu-snapshot"
NIM_IMAGE = "nvcr.io/nim/openfold/openfold3:latest"
NIM_PORT = 8000
GPU = "L40S"

MINUTES = 60

_NIM_START_SCRIPT = "/opt/nim/start_server.sh"
_READY_URL = f"http://127.0.0.1:{NIM_PORT}/v1/health/ready"
```

## Build the image from NVIDIA's private registry

NIM images live on NVIDIA's NGC registry (`nvcr.io`), which is private.
[`modal.Image.from_registry`](https://modal.com/docs/reference/modal.Image#from_registry)
pulls it using a [Secret](https://modal.com/docs/guide/secrets) named `nvcr-ngc`
that holds your NGC credentials. Create it once with:

```shell
modal secret create nvcr-ngc \
  REGISTRY_USERNAME='$oauthtoken' \
  REGISTRY_PASSWORD=<YOUR_NGC_API_KEY> \
  NGC_API_KEY=<YOUR_NGC_API_KEY>
```

We clear the image's `entrypoint` so Modal controls process startup, and set a
torch.compile thread cap that avoids contention during weight loading.

```python
nim_cache_vol = modal.Volume.from_name("openfold3-nim-cache", create_if_missing=True)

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

The NIM downloads ~10–15 GB of model weights into `/opt/nim/.cache` on first
boot. We mount a [Modal Volume](https://modal.com/docs/guide/volumes) there so
that cache persists across containers.

## Launch and health-check helpers

NIM images expose a launcher in a few different shapes depending on version, so
we probe for `start_server.sh`, then `nim-serve`, then `nim serve`. The readiness
helper blocks until the container's own `/v1/health/ready` returns `200`, while
also failing fast if the server process dies.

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

We wrap the server in a [`@app.cls`](https://modal.com/docs/guide/lifecycle-functions)
so we can use lifecycle hooks. The key flags:

- `enable_memory_snapshot=True` plus `experimental_options={"enable_gpu_snapshot": True}`
  turn on [GPU memory snapshotting](https://modal.com/docs/guide/memory-snapshot).
- `@modal.enter(snap=True)` runs *before* the snapshot is taken: we start the
  NIM, wait until it is fully ready (weights loaded onto the GPU), and the
  snapshot captures that warm state.
- `@modal.enter(snap=False)` runs *after* a snapshot restore: we re-confirm the
  server is serving before accepting traffic.
- `@modal.web_server(port=NIM_PORT)` exposes the NIM's own HTTP server. The
  function body is empty — the NIM process started in `startup` is doing the
  serving; this decorator just publishes the port.
- `max_containers=1` keeps a single replica; `scaledown_window` keeps it warm
  for 15 minutes after the last request.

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
class OpenFold3NimServer:
    @modal.enter(snap=True)
    def startup(self):
        """Start NIM, wait until ready (includes internal warmup), then snapshot."""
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

OpenFold3 predicts proteins, nucleic acids, ligands, and multi-entity
assemblies. This payload is the protein–DNA complex (PDB `5GNJ`) from the
[build.nvidia.com OpenFold3 deploy page](https://build.nvidia.com/openfold/openfold3),
with a single-sequence CSV MSA for the protein chain.

```python
def smoke_payload() -> dict[str, Any]:
    """Protein-DNA complex from build.nvidia.com/openfold/openfold3 deploy (PDB: 5GNJ)."""
    protein_sequence = (
        "MGREEPLNHVEAERQRREKLNQRFYALRAVVPNVSKMDKASLLGDAIAYINELKSKVVKTESEKLQIKNQLEEVKLELAGRLEHHHHHH"
    )
    msa_alignment_csv = (
        "key,sequence\n"
        "-1,MGREEPLNHVEAERQRREKLNQRFYALRAVVPNVSKMDKASLLGDAIAYINELKSKVVKTESEKLQIKNQLEEVKLELAGRLEHHHHHH"
    )
    dna_sequence_b = "AGGAACACGTGACCC"
    dna_sequence_c = "TGGGTCACGTGTTCC"

    return {
        "request_id": "5GNJ",
        "inputs": [
            {
                "input_id": "5GNJ",
                "molecules": [
                    {
                        "type": "protein",
                        "id": "A",
                        "sequence": protein_sequence,
                        "msa": {
                            "main_db": {
                                "csv": {
                                    "alignment": msa_alignment_csv,
                                    "format": "csv",
                                }
                            }
                        },
                    },
                    {
                        "type": "dna",
                        "id": "B",
                        "sequence": dna_sequence_b,
                    },
                    {
                        "type": "dna",
                        "id": "C",
                        "sequence": dna_sequence_c,
                    },
                ],
                "output_format": "pdb",
            }
        ],
    }
```

## Drive the deployed endpoint

The smoke test polls the public `/v1/health/ready` route (a `503` means the NIM
is still loading), then POSTs to the OpenFold3 predict route and saves the full
JSON response. OpenFold3's local/Modal predict path has **no** `/v1/` prefix.

```python
async def _run_smoke(url: str, ready_deadline_sec: int = 30 * MINUTES) -> None:
    """Poll /v1/health/ready, then POST 5GNJ protein-DNA predict."""
    import asyncio
    import json

    import aiohttp

    payload = smoke_payload()
    poll_sleep_sec = 10
    short_timeout = aiohttp.ClientTimeout(total=15, connect=10)
    ready_path = "/v1/health/ready"
    predict_path = "/biology/openfold/openfold3/predict"

    print(f"OpenFold3 NIM URL: {url}")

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

        print(f"POST {predict_path} (5GNJ protein-DNA smoke test)...")
        async with session.post(
            predict_path,
            json=payload,
            headers={"accept": "application/json", "Content-Type": "application/json"},
            timeout=aiohttp.ClientTimeout(total=30 * MINUTES),
        ) as resp:
            text = await resp.text()
            resp.raise_for_status()
            try:
                data = json.loads(text)
                outputs = data.get("outputs") or []
                n_structures = len(
                    (outputs[0].get("structures_with_scores") or []) if outputs else []
                )
                print(f"Predict succeeded: {n_structures} structure(s) returned.")
                print(json.dumps(data, indent=2)[:200])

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

`modal run` uses the `local_entrypoint`, which spins up an **ephemeral** app
(snapshots disabled) and smoke-tests it. Running the file directly with
`python` instead attaches to the already-**deployed** app via
[`modal.Cls.from_name`](https://modal.com/docs/reference/modal.Cls#from_name),
so you exercise the snapshot-restore path on a warm worker.

```python
@app.local_entrypoint()
async def test(ready_deadline_sec: int = 30 * MINUTES):
    """Smoke test via ephemeral app (``modal run``). Snapshots are disabled."""
    url = OpenFold3NimServer().serve.get_web_url()
    await _run_smoke(url, ready_deadline_sec=ready_deadline_sec)


if __name__ == "__main__":
    import asyncio

    DeployedOpenFold3NimServer = modal.Cls.from_name(APP_NAME, "OpenFold3NimServer")
    server = DeployedOpenFold3NimServer()

    try:
        print("calling OpenFold3 NIM inference server")
        asyncio.run(_run_smoke(server.serve.get_web_url()))
    except modal.exception.NotFoundError as e:
        raise RuntimeError(
            f"To take advantage of GPU snapshots, deploy first with "
            f"modal deploy {__file__}"
        ) from e
```
