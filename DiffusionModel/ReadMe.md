# Diffusion model

Based on OpenAI's [guided-diffusion](https://github.com/openai/guided-diffusion), the codebase for [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233).

## Setup

Clone guided-diffusion and replace these files with ours:

- `image_datasets.py` → `guided_diffusion/image_datasets.py`
- `image_sample.py` → `scripts/image_sample.py`

Then create the environment and change the hard-coded paths in both files:

```bash
conda env create -f environment.yml
conda activate guidedDiffusion
```

## Training

```bash
MODEL_FLAGS="--image_size 256 --num_channels 64 --num_res_blocks 3"
DIFFUSION_FLAGS="--diffusion_steps 4000 --noise_schedule linear"
TRAIN_FLAGS="--lr 1e-4 --batch_size 32"

python /path_to_proj/scripts/image_train.py --data_dir /path_to_proj/datasets/ $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS
```

## Sampling

Use the same model and diffusion flags as for training:

```bash
python /path_to_proj/scripts/image_sample.py --model_path /path_to_proj/guided_diffusion/model030000.pt $MODEL_FLAGS $DIFFUSION_FLAGS
```
