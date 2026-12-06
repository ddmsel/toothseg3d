# toothseg3d: ToothGroupNetwork tooth segmentation of 3D intraoral scans on CPU and Apple silicon

A small add-on that runs ToothGroupNetwork (Lim et al., winner of the 3DTeethSeg'22 challenge) for tooth segmentation and FDI numbering of 3D intraoral scans without an NVIDIA GPU. It works on a plain CPU or on Apple silicon through PyTorch MPS.

This repository does not contain ToothGroupNetwork itself or its trained weights. Both come from the original authors at https://github.com/limhoyeon/ToothGroupNetwork. All credit for the model belongs to them, and their terms apply to their code and weights.

## Authors

- David Selvaraj, Case Western Reserve University School of Dental Medicine (dms256@case.edu, ORCID 0000-0003-4055-9493)
- Claude (Anthropic), AI coding assistant

## What is here

| File | What it does |
| --- | --- |
| `tgn_cpu_no_cuda.patch` | Replaces the CUDA `pointops` extension with plain PyTorch versions of the same operations (furthest point sampling, k nearest neighbours, grouping, interpolation), and removes the hard CUDA calls in `models/modules/cbl_point_transformer/blocks.py`. Same function signatures, so the rest of the code is unchanged. |
| `run_tgn.py` | Inference runner that uses `trimesh` instead of `open3d`, sends tensors to MPS or CPU, and writes per-vertex FDI labels to JSON. |

## Setup

```bash
git clone https://github.com/limhoyeon/ToothGroupNetwork.git
cd ToothGroupNetwork
git checkout d7e16a4b          # the commit the patch was written against
git apply /path/to/tgn_cpu_no_cuda.patch
cp /path/to/run_tgn.py .
pip install torch numpy scipy scikit-learn trimesh
```

Download the pretrained checkpoints from the original authors' Google Drive folder, linked in the Inference section of their README:

https://drive.google.com/drive/folders/15oP0CZM_O_-Bir18VbSM8wRUEzoyLXby

Download `ckpts(new).zip`, unzip it and place `tgnet_fps.h5` and `tgnet_bdl.h5` in `ckpts/`. The weights are not redistributed here because the original repository has no licence. The copies used for our work had these SHA-256 checksums:

```
024f585f20924c08eafced8fdc633015b0cc8bba04301d585b4cf7a0c02206b6  tgnet_fps.h5
5ec7780d7d645af522c6f2888093e5ca8e11c631d0e13798d208ba2a157554d1  tgnet_bdl.h5
```

## Usage

```bash
python run_tgn.py ckpts out_dir scan_lower.stl scan_upper.stl
```

Each mesh must be in the Teeth3DS frame (x toward the patient's left, y toward the back, z the same direction for both jaws). Files whose name contains "lower" get lower-jaw FDI numbers (quadrants 3 and 4). The device is MPS when available and CPU otherwise; set `DEV=cpu` to force the CPU. Output per scan is `out_dir/<name>.json` with semantic (`sem`, FDI number or 0 for gingiva) and instance (`ins`) labels per vertex of the input mesh.

When orienting scans into this frame, use rotations only. A mirror image swaps left and right, so the FDI numbers it returns would be on the wrong side.

## Use in research

Used to segment the Bite2Text 3D scans that gave the true side labels in "Which side is which? An explainable machine learning audit of side labels in multi-view intraoral photographs" (Journal of Dentistry, submitted). Code for that paper: https://github.com/ddmsel/oralscan

Please cite the ToothGroupNetwork authors and the 3DTeethSeg'22 challenge paper (https://arxiv.org/abs/2305.18277) when using this.
