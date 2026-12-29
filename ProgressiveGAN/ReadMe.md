# Progressive GAN

Based on NVIDIA's [progressive_growing_of_gans](https://github.com/tkarras/progressive_growing_of_gans). Training data is stored as TFRecords.

> [!WARNING]
> This code uses TensorFlow 1.14 and does not work with newer graphics cards, such as the RTX 3090 (Ampere architecture).

1. Clone the upstream repository and replace `dataset_tool.py`, `misc.py` and `train.py` with the files in this folder.
2. Create the environment:

   ```bash
   conda env create -f environment_gan.yml
   conda activate mypgan3d
   ```

3. Modify `config.py` in the upstream code to use your dataset.
4. Start training:

   ```bash
   python train.py
   ```
