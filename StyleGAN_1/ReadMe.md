# StyleGAN

Based on NVIDIA's TensorFlow implementation of [StyleGAN](https://github.com/NVlabs/stylegan), from the paper:

> **A Style-Based Generator Architecture for Generative Adversarial Networks**<br>
> Tero Karras (NVIDIA), Samuli Laine (NVIDIA), Timo Aila (NVIDIA)<br>
> https://arxiv.org/abs/1812.04948

Training data is stored as TFRecords.

## Setup

Clone the upstream repository, add the files in this folder, and create the environment:

```bash
conda env create -f environment.yml
conda activate styleGAN_1
```

## Training

Change the paths in `config.py` and select the number of GPUs in `train.py`, then run:

```bash
python train.py
```

## Sampling

Set `pkl_path`, `output_dir` and `num_images` in `Generate_Samples.py`, then run:

```bash
python Generate_Samples.py
```
