# Scoil3 Baseline

Date: 2026-11-10

## Environment

- Remote host: `142.86.6.90`
- GPU: Tesla V100-SXM2 32 GB
- TripoSR revision: `107cefdc244c39106fa830359024f6a2f1c78871`
- Depth Anything revision: `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf`
- Inference mode: remote GPU only
- Mesh extraction: marching cubes 256

## First real run

- Input: `data/testset/sample-building.jpg`
- Job: `f6b32fd496934d958097c765e547c43c`
- Worker elapsed runtime: about 31.5 seconds, including model initialization
- GPU snapshot: 6622 MiB and 99% utilization (whole GPU, not isolated peak)
- Remote artifacts: OBJ about 6.1 MB, GLB about 2.3 MB
- Output tier: `concept-preview`
- Local GLB: 2,336,220 bytes; glTF binary magic verified; job completed
- Scale calibrated: no
- Collision: no
- LOD: no
- Unreal validation: no

## Findings

The original remote TripoSR environment failed when exporting GLB because its
old trimesh called the removed NumPy 2 `ndarray.ptp` API. The rebuild now
exports OBJ in the TripoSR environment and converts OBJ to GLB in the shared
conversion environment after pinning NumPy to 1.26.4.

The remote model completed successfully. The first local artifact download was
interrupted by the SSH connection, so the runner now retries downloads through
a temporary file and retains the remote manifest and inference log for
diagnosis.

This is one building-image smoke test, not the required 30 licensed asset
images. Visual inspection, geometry statistics, licenses, and the three UE
examples remain outstanding. The first phase is not accepted yet.
