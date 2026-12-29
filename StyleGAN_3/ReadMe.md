# StyleGAN3

Based on NVIDIA's [stylegan3](https://github.com/NVlabs/stylegan3) repository.

## Setup

Clone the upstream repository and replace these files with ours, changing the hard-coded data paths:

- `dataset.py` → `training/dataset.py`
- `training_loop.py` → `training/training_loop.py`
- `gen_images.py` → `gen_images.py`

The upstream Docker container can be converted to a Singularity container:

```bash
singularity build stylegan3_pytorch_tf_latest.sif Dockerfile
```

## Training

Different gamma values can be used. On a Slurm cluster, put the command in a script and submit it with `sbatch`.

```bash
singularity exec --no-home --nv -H homeDirectory/ -B baseDirectory/ \
  stylegan3_pytorch_tf_latest.sif \
  python train.py --outdir=outputDirectory --cfg=stylegan3-t --data=data/T1/ \
  --gpus=4 --batch=32 --gamma=5 --mirror=1
```

## Sampling

The range given to `--seeds` controls the number of samples.

```bash
singularity exec --no-home --nv -H $PWD:homeDirectory/ -B baseDirectory/ \
  stylegan3_pytorch_tf_latest.sif \
  python gen_images.py --outdir=outputDirectory --trunc=1 --seeds=2-100002 \
  --network=savedmodel/network-snapshot-025000.pkl
```
