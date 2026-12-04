---
name: nim-on-modal
description: >
  Deploy NVIDIA BioNeMo NIM containers as serverless GPU web services on Modal.
  Use this skill whenever the user wants to run, host, serve, or deploy a NIM
  (OpenFold3, Boltz-2, MSA-Search, GenMol, DiffDock, RFdiffusion, ProteinMPNN,
  MolMIM, Evo2, OpenFold2, or any nvcr.io NIM image) on Modal rather than local
  Docker or the hosted NVIDIA API. Triggers on: deploy NIM on Modal, NIM Modal
  app, modal deploy NIM, serverless NIM, GPU memory snapshot NIM, from_registry
  nvcr.io, web_server NIM, autoscaling NIM endpoint.
license: Apache-2.0
allowed-tools: Bash, Read, Write, AskUserQuestion
---

# Deploy NIM Containers on Modal

Run NVIDIA BioNeMo NIM containers as autoscaling, serverless GPU web services on
[Modal](https://modal.com). Modal pulls the NIM image straight from NVIDIA's
private registry, runs it on a GPU, and exposes the NIM's own HTTP API to the
internet — no Kubernetes, no manual GPU provisioning. Optional GPU memory
snapshots cut cold starts from minutes to seconds.

Use this skill for hosting a NIM as a persistent endpoint. For the individual
NIM request/response schemas, read the matching `nim-models/<nim>-nim/SKILL.md`.
For local Docker or the hosted NVIDIA API instead of Modal, use those NIM
skills directly.

## Prerequisites

- A Modal account with the CLI authenticated (`modal token new`). See the
  `modal` skill for CLI and SDK guidance.
- An NGC API key with entitlement to the target NIM image.
- A Modal [Secret](https://modal.com/docs/guide/secrets) holding the NGC
  registry credentials. **Check for an existing one first** — any secret with
  the three keys below works, regardless of name (`modal secret list`; common
  names are `nvcr-ngc` or `ngc-secret`). Reuse it instead of creating a
  duplicate, and pass its name to `from_registry`/`secrets=`. Create one only
  if none exists:

```bash
modal secret create nvcr-ngc \
  REGISTRY_USERNAME='$oauthtoken' \
  REGISTRY_PASSWORD="$NGC_API_KEY" \
  NGC_API_KEY="$NGC_API_KEY"
```

`REGISTRY_USERNAME`/`REGISTRY_PASSWORD` let `from_registry` pull the private
image; `NGC_API_KEY` is injected into the running container for first-run model
downloads. Do not print or echo the key. To confirm a found secret has the
right keys without leaking values, run a one-off function that prints only
presence booleans (`bool(os.environ.get("REGISTRY_USERNAME"))`, etc.).

## The Deployment Pattern

Every NIM-on-Modal deployment is the same shape. A NIM container already bundles
an HTTP server and a `/v1/health/ready` endpoint, so Modal's job is just to run
it on a GPU and publish its port.

1. Pull the image with
   [`modal.Image.from_registry(NIM_IMAGE, secret=...)`](https://modal.com/docs/reference/modal.Image#from_registry),
   clear its `entrypoint([])` so Modal controls startup.
2. Mount a [Volume](https://modal.com/docs/guide/volumes) at `/opt/nim/.cache`
   so the 10–15 GB of model weights persist across containers.
3. In an [`@app.cls`](https://modal.com/docs/guide/lifecycle-functions), start
   the NIM in `@modal.enter`, block on its `/v1/health/ready`, then expose the
   port with [`@modal.web_server(port=8000)`](https://modal.com/docs/guide/webhooks#non-asgi-web-servers).
   The web_server body is empty — the NIM process is the server.
4. Pass `secrets=[modal.Secret.from_name("nvcr-ngc")]` and a GPU (`gpu="L40S"`
   for short jobs; an 80 GB `A100-80GB`/`H100` for large sequences).

Minimal skeleton:

```python
import modal

NIM_IMAGE = "nvcr.io/nim/openfold/openfold3:latest"
NIM_PORT = 8000

cache = modal.Volume.from_name("openfold3-nim-cache", create_if_missing=True)
image = (
    modal.Image.from_registry(NIM_IMAGE, secret=modal.Secret.from_name("nvcr-ngc"))
    .entrypoint([])
)
app = modal.App("openfold3-nim")


@app.cls(
    image=image,
    gpu="L40S",
    volumes={"/opt/nim/.cache": cache},
    secrets=[modal.Secret.from_name("nvcr-ngc")],
    scaledown_window=15 * 60,
    timeout=45 * 60,
)
class NimServer:
    @modal.enter()
    def start(self):
        import subprocess
        self.proc = subprocess.Popen(["/bin/bash", "/opt/nim/start_server.sh"])
        # block until http://127.0.0.1:8000/v1/health/ready returns 200

    @modal.web_server(port=NIM_PORT, startup_timeout=45 * 60)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        self.proc.terminate()
```

## GPU Memory Snapshots

NIMs spend most of their cold start loading weights onto the GPU. Modal's
[GPU memory snapshots](https://modal.com/docs/guide/memory-snapshot) capture the
warm GPU state once, then restore it on later cold starts. Enable with:

- `enable_memory_snapshot=True` and
  `experimental_options={"enable_gpu_snapshot": True}` on `@app.cls`,
- `@modal.enter(snap=True)` to start the NIM and wait until ready *before* the
  snapshot is taken,
- `@modal.enter(snap=False)` to re-verify readiness *after* a restore.

Snapshots are only created for **deployed** apps (`modal deploy`), not ephemeral
`modal run` invocations.

## Deploy, Test, Operate

```bash
modal deploy <file>.py            # persistent app; builds snapshot
modal run <file>.py               # ephemeral app + smoke test (no snapshot)
python <file>.py                  # smoke test the deployed URL on a warm worker
modal app logs <app-name> -f      # stream logs
modal app stop -y <app-name>      # tear down
```

Drive the deployed endpoint by polling the public `/v1/health/ready` (a `503`
means the NIM is still loading) and then POSTing to the NIM's predict route.

## Per-NIM Differences

The pattern is identical across NIMs; only a few values change. Confirm the
image tag, port, and route against the NIM's own `nim-models/<nim>-nim` skill.

| NIM | Image | Predict / action route |
|---|---|---|
| OpenFold3 | `nvcr.io/nim/openfold/openfold3:latest` | `/biology/openfold/openfold3/predict` |
| Boltz-2 | `nvcr.io/nim/mit/boltz2:latest` | `/biology/mit/boltz2/predict` |
| MSA-Search | `nvcr.io/nim/colabfold/msa-search:2` | `/biology/colabfold/msa-search/predict` |
| GenMol | `nvcr.io/nim/nvidia/genmol:latest` | `/generate` |
| DiffDock | `nvcr.io/nim/mit/diffdock:2.2.0` | `/molecular-docking/diffdock/generate` |

Other NIM-specific knobs seen in the examples:

- **MSA-Search** selects a database profile via the `NIM_MODEL_PROFILE` env var
  (use the small PDB70-only profile to keep the cache tiny).
- **GenMol** reads `NIM_HTTP_API_PORT` and `NVIDIA_VISIBLE_DEVICES` from the env.
- **DiffDock** is pinned to `2.2.0` (not `:latest`) and that image does **not**
  expose `python` on `PATH`, so `from_registry` needs `add_python="3.11"`
  (see below). It also needs ≥24 GB VRAM and large `/dev/shm`.
- Most NIMs predict on a route with **no** `/v1/` prefix, while health checks
  live under `/v1/health/ready`.

### `add_python` for images without a discoverable Python

`from_registry` runs a small Modal agent inside the image and expects `python`
(plus `pip`) on `PATH`. The `:latest` NIMs (OpenFold3, Boltz-2, GenMol,
MSA-Search) satisfy this, but some pinned/older tags — notably
`diffdock:2.2.0` — do not, and the build fails with *"We were unable to
determine the version of Python installed in the Image."* Add a standalone
interpreter for the Modal harness; the NIM still serves from its own bundled
environment via `start_server.sh`:

```python
modal.Image.from_registry(
    "nvcr.io/nim/mit/diffdock:2.2.0",
    secret=modal.Secret.from_name("ngc-secret"),
    add_python="3.11",
).entrypoint([])
```

## Worked Examples

Full literate walkthroughs (image, snapshot setup, smoke test) live in
[`examples/`](./examples/index.md):

- [OpenFold3](./examples/OF3_deploy_gpu_snapshot.md) — the most annotated;
  start here for the shared pattern.
- [Boltz-2](./examples/Boltz2_deploy_gpu_snapshot.md)
- [MSA-Search](./examples/MSA_deploy_gpu_snapshot.md)
- [GenMol](./examples/GenMol_deploy_gpu_snapshot.md)
- [DiffDock](./examples/DiffDock_deploy_gpu_snapshot.md) — pinned tag; shows the
  `add_python` workaround.

## Sizing and Cost

- Match the GPU to the workload: `L40S` (48 GB) handles short sequences and
  smoke tests; sequences over ~1800 residues or large complexes need an 80 GB
  `A100-80GB` or `H100`.
- `scaledown_window` controls how long a warm replica lingers after the last
  request; pair a short window with snapshots for cheap, fast cold starts.
- `max_containers=1` pins a single replica; raise it (and `@modal.concurrent`)
  to autoscale under load.

## Troubleshooting

- **Image pull denied / 401**: the NGC Secret is missing/misnamed or the NGC
  key lacks entitlement to that image. Confirm the secret name you passed to
  `from_registry`/`secrets=` matches one in `modal secret list`.
- **"unable to determine the version of Python installed in the Image"**: the
  image has no `python` on `PATH`. Pass `add_python="3.11"` to `from_registry`
  (see the `add_python` note above). Seen on `diffdock:2.2.0`.
- **`startup_timeout` exceeded**: first boot downloads 10–15 GB of weights; raise
  the timeout and confirm the cache Volume is mounted at `/opt/nim/.cache`.
- **`No NIM launcher found`**: the image lacks `/opt/nim/start_server.sh`; probe
  for `nim-serve` or `nim serve` (see the examples' `_nim_launch_cmd`).
- **Predict returns 404**: drop the `/v1/` prefix from the predict route (health
  checks keep it).
- **OOM during load**: move to an 80 GB GPU or shorten the input.
