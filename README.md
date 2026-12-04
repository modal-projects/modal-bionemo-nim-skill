# modal-bionemo-nim-skill

An Agent Skill for deploying NVIDIA [BioNeMo NIM](https://docs.nvidia.com/nim/) containers using serverless GPUs on [Modal](https://modal.com).

Use this skill with your coding agent to stand up private, autoscaling endpoints for models such as OpenFold3, Boltz-2, MSA-Search, GenMol, and DiffDock without managing infrastructure. Your agent can deploy models on demand and run full computational pipelines with a single prompt. After following the setup instructions below, try it out by asking your agent to "Design a binder for eGFP."

## Companion Skills

This skill handles deploying and hosting NIM containers on Modal. For best performance, combine it with:

- **[BioNeMo Agent Toolkit](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit)** — skills for individual BioNeMo NIMs, including model-specific request/response schemas and workflows.
- **Modal skills** — Modal CLI and SDK guidance, installed with:

  ```bash
  modal skills install
  ```

## Prerequisites

- A Modal account with the CLI authenticated (`modal token new`)
- An NGC API key
- A Modal Secret with `REGISTRY_USERNAME`, `REGISTRY_PASSWORD`, and `NGC_API_KEY`