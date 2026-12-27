<h1 align="center">Painter's GS</h1>

<p align="center"><strong>Progressive Residual Learning for Gaussian Splatting</strong></p>

<p align="center">
  <a href="https://jonggul2.github.io/">Jongyoon Kim</a> · Hyunbae Kim · <a href="https://sites.google.com/view/jungdam">Jungdam Won</a><br>
  Seoul National University
</p>

<p align="center">
  <a href="https://jonggul2.github.io/painters-gs/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.37777"><img src="https://img.shields.io/badge/arXiv-2612.37777-b31b1b" alt="arXiv: 2612.37777"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-Gaussian--Splatting-green" alt="License: Gaussian-Splatting"></a>
</p>

<p align="center">
  <img src="assets/teaser.webp" width="100%" alt="Layer 0 plus Layer 1 plus Layer 2 plus more layers equals Painter's GS, on a crop of bonsai">
</p>

This repository contains the official implementation of Painter's GS, which adds a residual layer on top of an existing
Gaussian splatting method.

## Installation

Requires Linux and an NVIDIA GPU with driver 575 or newer. The conda environment brings CUDA 12.9, PyTorch 2.8 and the
compiler, so no system CUDA toolkit is needed; creating it compiles the CUDA extensions for your GPU.

```bash
git clone https://github.com/jonggul2/Painters-GS.git
cd Painters-GS
conda env create --file environment.yml
conda activate painters_gs
```

## Datasets

Download the two benchmark archives and unzip them into `data/`:

```bash
mkdir -p data/mipnerf360
wget https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip 360_v2.zip -d data/mipnerf360
unzip tandt_db.zip -d data
```

This gives the 11 scenes of the paper:

```
data/
├── mipnerf360/   bicycle bonsai counter garden kitchen room stump
├── tandt/        train truck
└── db/           drjohnson playroom
```

## Training and Evaluation

### All scenes

```bash
python full_eval.py --base ResGS                 # ResGS + Painter's GS
python full_eval.py --base ResGS --mode vanilla  # ResGS alone
python full_eval.py --base all --mode all        # every row of the results table
```

`--base` selects the base method, see [Base methods](#base-methods) for all names.

Per-scene results are saved to `output/<base>_Painters/<scene>/results.json` (`output/<base>_vanilla/<scene>/results.json`
for the base method alone).

### Single scene

```bash
python train.py --base ResGS -s data/mipnerf360/bicycle -m output/bicycle --eval
python render.py -m output/bicycle
python metrics.py -m output/bicycle
```

For the benchmark scenes, `train.py` applies the per-scene settings of `full_eval.py` by itself and prints them. A flag
you pass wins.

### Base methods

| `--base` | Method |
|---|---|
| `GaussianSplatting` | [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) |
| `ScaffoldGS` | [Scaffold-GS](https://github.com/city-super/Scaffold-GS) |
| `MipSplatting` | [Mip-Splatting](https://github.com/autonomousvision/mip-splatting) |
| `IBGS` | [IBGS](https://github.com/HoangChuongNguyen/ibgs) |
| `StudentSplattingScooping` | [SSS](https://github.com/realcrane/3D-student-splatting-and-scooping) |
| `MCMC3DGS` | [3DGS-MCMC](https://github.com/ubc-vision/3dgs-mcmc) |
| `DBS` | [DBS](https://github.com/RongLiu-Leo/beta-splatting) |
| `AuGS` | [AuGS](https://github.com/XiaoXinyyx/AuGS_Code) |
| `ResGS` | [ResGS](https://github.com/yanzhelyu/ResGS) |

```
├── bases/          original code (unmodified)
└── painters/
    ├── methods/    per-method training and kernels
    ├── residual/   residual layer
    └── cuda/       shared kernels
```

## Results

PSNR / SSIM / LPIPS averages per benchmark on one RTX 6000 Ada.

| Method | Mip-NeRF360 (7 scenes) | Tanks&Temples | Deep Blending |
|---|---|---|---|
| 3DGS | 29.38 / 0.880 / 0.167 | 23.89 / 0.851 / 0.170 | 29.77 / 0.902 / 0.241 |
| 3DGS + Painter's GS | 30.04 / 0.884 / 0.157 | 24.17 / 0.852 / 0.162 | 29.94 / 0.905 / 0.238 |
| Scaffold-GS | 29.58 / 0.879 / 0.173 | 24.17 / 0.851 / 0.174 | 30.32 / 0.906 / 0.255 |
| Scaffold-GS + Painter's GS | 30.19 / 0.883 / 0.161 | 24.97 / 0.861 / 0.157 | 30.52 / 0.907 / 0.249 |
| Mip-Splatting | 29.58 / 0.890 / 0.149 | 23.76 / 0.856 / 0.157 | 29.40 / 0.899 / 0.241 |
| Mip-Splatting + Painter's GS | 30.15 / 0.892 / 0.145 | 24.21 / 0.858 / 0.154 | 29.49 / 0.901 / 0.242 |
| IBGS | 30.20 / 0.890 / 0.153 | 24.82 / 0.867 / 0.148 | 29.97 / 0.907 / 0.240 |
| IBGS + Painter's GS | 30.39 / 0.892 / 0.150 | 25.03 / 0.865 / 0.150 | 30.20 / 0.908 / 0.238 |
| SSS | 29.92 / 0.893 / 0.145 | 24.78 / 0.868 / 0.140 | 30.16 / 0.906 / 0.246 |
| SSS + Painter's GS | 30.41 / 0.895 / 0.143 | 25.24 / 0.871 / 0.140 | 30.49 / 0.907 / 0.248 |
| 3DGS-MCMC | 29.85 / 0.896 / 0.145 | 24.61 / 0.869 / 0.146 | 29.89 / 0.906 / 0.238 |
| 3DGS-MCMC + Painter's GS | 30.54 / 0.899 / 0.141 | 25.23 / 0.870 / 0.146 | 30.28 / 0.908 / 0.238 |
| DBS (30k) | 30.05 / 0.893 / 0.145 | 24.65 / 0.866 / 0.145 | 29.78 / 0.908 / 0.235 |
| DBS (30k) + Painter's GS | 30.61 / 0.897 / 0.140 | 25.35 / 0.870 / 0.144 | 30.27 / 0.909 / 0.235 |
| AuGS | 30.63 / 0.899 / 0.141 | 25.13 / 0.873 / 0.142 | 30.11 / 0.907 / 0.232 |
| AuGS + Painter's GS | 30.75 / 0.900 / 0.136 | 25.39 / 0.873 / 0.137 | 30.17 / 0.907 / 0.230 |
| ResGS | 29.98 / 0.897 / 0.136 | 24.28 / 0.866 / 0.132 | 29.85 / 0.902 / 0.227 |
| ResGS + Painter's GS | 30.80 / 0.903 / 0.133 | 25.07 / 0.873 / 0.130 | 30.55 / 0.911 / 0.219 |

## Citation

```bibtex
@misc{kim2026paintersgs,
  title  = {{Painter's GS}: Progressive Residual Learning for Gaussian Splatting},
  author = {Kim, Jongyoon and Kim, Hyunbae and Won, Jungdam},
  year   = {2026},
  eprint = {2612.37777},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.37777}
}
```

## Acknowledgements

This project is built upon [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [Scaffold-GS](https://github.com/city-super/Scaffold-GS), [Mip-Splatting](https://github.com/autonomousvision/mip-splatting), [IBGS](https://github.com/HoangChuongNguyen/ibgs), [SSS](https://github.com/realcrane/3D-student-splatting-and-scooping), [3DGS-MCMC](https://github.com/ubc-vision/3dgs-mcmc), [DBS](https://github.com/RongLiu-Leo/beta-splatting), [AuGS](https://github.com/XiaoXinyyx/AuGS_Code), and [ResGS](https://github.com/yanzhelyu/ResGS).
The per-Gaussian backward strategy and the fused SSIM kernel are adapted from [Taming-3DGS](https://github.com/humansensinglab/taming-3dgs), and the AccuTile scheme from [Speedy-Splat](https://github.com/j-alex-hanson/speedy-splat).
We thank all the authors for their great work.

## License

Code is licensed under the [Gaussian-Splatting License](LICENSE.md). The code in `bases/` keeps the license of each project.
