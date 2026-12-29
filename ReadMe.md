<div align="center">

# ASSIST: Generative Models for Brain MRI

**Synthetic brain tumor MR images from GANs and diffusion models, and segmentation networks trained on them**

[![Paper](https://img.shields.io/badge/Paper-Scientific%20Data-c0392b)](https://doi.org/10.1038/s41597-024-03073-x)
[![arXiv](https://img.shields.io/badge/arXiv-2306.02986-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2306.02986)
[![Data and models](https://img.shields.io/badge/Data%20%26%20models-AIDA%20Data%20Hub-1f6feb)](https://doi.org/10.23698/aida/synthetic/brgandi)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

[Overview](#overview) · [Samples](#samples) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Data and models](#data-and-trained-models) · [Citation](#citation)

</div>

## Overview

Sharing medical images is often complicated by ethics, anonymization and data protection rules. Synthetic images could make sharing easier, but only if networks trained on them perform well enough.

This repository contains the code for our paper [*Brain tumor segmentation using synthetic MR images - A comparison of GANs and diffusion models*](https://doi.org/10.1038/s41597-024-03073-x) (Scientific Data, 2024). We train five generative models on the BraTS 2020 and 2021 datasets, then use their synthetic images to train two segmentation networks, a U-Net and a Swin transformer.

**Main findings**

- Segmentation networks trained on synthetic images reach Dice scores that are **80%–90%** of those obtained when training with real images.
- Diffusion models can **memorize training images** if the original dataset is too small.
- Sharing synthetic medical images is a viable alternative to sharing real ones, but further work is required.

## Samples

Each model generates four MR contrasts together with the matching tumor segmentation mask. The top row shows real BraTS 2020 images; the other rows are synthetic.

<p align="center">
  <img src="Samples_Brats20.png" width="720" alt="Grid of brain MR slices. Columns: T1w, T1wCE, T2w, T2 FLAIR and segmentation mask. Rows: real BraTS 2020 images, then Progressive GAN, StyleGAN1, StyleGAN2, StyleGAN3 and diffusion model samples.">
</p>

## Repository structure

| Folder | Contents | Based on |
| --- | --- | --- |
| [`Preparation`](Preparation) | MATLAB script that splits BraTS volumes into 2D slices, with the subject permutations we used | – |
| [`ProgressiveGAN`](ProgressiveGAN) | Progressive GAN training (TensorFlow) | [tkarras/progressive_growing_of_gans](https://github.com/tkarras/progressive_growing_of_gans) |
| [`StyleGAN_1`](StyleGAN_1) | StyleGAN sampling (TensorFlow) | [NVlabs/stylegan](https://github.com/NVlabs/stylegan) |
| [`StyleGAN_2`](StyleGAN_2) | StyleGAN2 training and sampling (PyTorch) | [NVlabs/stylegan3](https://github.com/NVlabs/stylegan3) |
| [`StyleGAN_3`](StyleGAN_3) | StyleGAN3 training and sampling (PyTorch) | [NVlabs/stylegan3](https://github.com/NVlabs/stylegan3) |
| [`DiffusionModel`](DiffusionModel) | Diffusion model training and sampling (PyTorch) | [openai/guided-diffusion](https://github.com/openai/guided-diffusion) |
| [`Segmentation`](Segmentation) | 2D U-Net training, evaluation and result tables | [jvanvugt/pytorch-unet](https://github.com/jvanvugt/pytorch-unet) |
| [`Segmentation-transformer`](Segmentation-transformer) | Swin transformer segmentation configuration | [open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation) |

## Getting started

```bash
git clone https://github.com/muhamadusman/Assist.git
```

1. **Prepare the data.** Get the BraTS data from its organizers, then use the script in [`Preparation`](Preparation) to split the volumes into 2D slices.
2. **Train a generative model.** The generative model folders hold only the files we changed. Clone the upstream repository from the table above, copy our files over their counterparts, and follow the README in that folder.
3. **Generate synthetic images** with the sampling script for that model.
4. **Train and evaluate segmentation** with [`Segmentation`](Segmentation) (U-Net) or [`Segmentation-transformer`](Segmentation-transformer) (Swin transformer).

> [!NOTE]
> Each model has its own environment, so use a separate one per folder. Several scripts contain hard-coded paths that you need to change for your system.

## Data and trained models

The trained generative models and the generated synthetic images are shared on the [AIDA Data Hub](https://doi.org/10.23698/aida/synthetic/brgandi). See that page for access and terms of use.

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{akbar2024brain,
  title     = {Brain tumor segmentation using synthetic MR images - A comparison of GANs and diffusion models},
  author    = {Akbar, Muhammad Usman and Larsson, M{\aa}ns and Blystad, Ida and Eklund, Anders},
  journal   = {Scientific Data},
  volume    = {11},
  number    = {1},
  pages     = {259},
  year      = {2024},
  publisher = {Nature Publishing Group UK London},
  doi       = {10.1038/s41597-024-03073-x}
}
```

## Acknowledgements

This research was supported by the ITEA/VINNOVA project ASSIST (Automation, Surgery Support and Intuitive 3D visualization to optimize workflow in IGT SysTems, 2021-01954), LiU Cancer and the Åke Wiberg foundation.

Several of the generative models were trained on the supercomputing resource Berzelius (752 Nvidia A100 GPUs), provided by the National Supercomputer Centre at Linköping University, Sweden, and donated by the Knut and Alice Wallenberg Foundation.

## License

Released under the [MIT License](LICENSE). The upstream projects this code builds on have their own licenses.
