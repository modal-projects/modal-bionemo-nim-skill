# Examples

Literate walkthroughs for deploying BioNeMo NIM containers on Modal. Each one
deploys a single NIM as a snapshot-backed web server and includes a smoke test.
The OpenFold3 example is the most heavily annotated; the others reference it for
the shared pattern and focus on what is NIM-specific.

- Structure prediction
  - [Deploy the OpenFold3 NIM with GPU memory snapshots](./OF3_deploy_gpu_snapshot.md)
  - [Deploy the Boltz-2 NIM with GPU memory snapshots](./Boltz2_deploy_gpu_snapshot.md)
- Sequence search
  - [Deploy the MSA-Search NIM with GPU memory snapshots](./MSA_deploy_gpu_snapshot.md)
- Molecule generation
  - [Deploy the GenMol NIM with GPU memory snapshots](./GenMol_deploy_gpu_snapshot.md)
- Molecular docking
  - [Deploy the DiffDock NIM with GPU memory snapshots](./DiffDock_deploy_gpu_snapshot.md)
