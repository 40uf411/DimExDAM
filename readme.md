# 3D Adversarial Diffusion from 2D Slices

This repo trains a 3D U-Net generator in a DDPM-style diffusion process, but uses an adversarial loss instead of a denoising regression loss. The discriminator only sees 2D images, so the model learns a 3D volume distribution that matches the statistics of 2D slices.

**Overview**
- 3D U-Net (NCSN++ style) generator that predicts x0 in a diffusion chain.
- 2D discriminator trained on slices cut from generated 3D volumes.
- Training uses only 2D images (no paired 3D ground truth).

**Method**
- Sample a 3D noise volume.
- Run the reverse diffusion process with the 3D U-Net.
- Extract 2D slices along x/y/z from generated volumes.
- Train a 2D discriminator to distinguish real 2D slices vs generated slices.
- Update the generator via adversarial gradients; no pixelwise denoising loss is used.

**Layout**
- `train_ddgan.py`: training loop for adversarial diffusion on 3D volumes with 2D slice supervision.
- `test_ddgan.py`: sampling and visualization; saves slice grids and histograms.
- `datasets_prep/ms_dataset.py`: 2D slice dataset and cropping utilities.
- `score_sde/models/`: 3D U-Net generator and discriminator blocks.

**Setup**
- `pip install -r requirements.txt`
- `pip install comet_ml porespy`

If you do not want Comet logging, remove or guard the Comet import and experiment creation in `train_ddgan.py`.

**Data**
Training uses only 2D images. The trainer expects three lists of image paths for orthogonal directions `x`, `y`, and `z`. The simplest way is to edit the `data_paths` default inside `train_ddgan.py` to point at your files.

Each image is randomly cropped to `--image_size` and converted to a single grayscale channel. Make sure your images are at least `image_size x image_size`.

**Training**
After setting `data_paths`, run:

```bash
python train_ddgan.py --exp my_exp --dataset mydata --image_size 64 --num_timesteps 2
```

Common knobs:
- `--num_slices_per_direction`: how many slices per axis are sampled from each generated volume.
- `--generated_images`: how many 3D volumes are generated per iteration.
- `--num_timesteps`: diffusion steps (small values are common here).

Checkpoints and previews are written under `./saved_info/dd_gan/<dataset>/<exp>/`.

**Sampling**
This loads the newest `netG_*.pth` from the experiment folder and saves slice grids for x/y/z plus histograms.

```bash
python test_ddgan.py --exp my_exp --dataset mydata --image_size 64 --num_timesteps 2
```

Outputs go to `./saved_info/dd_gan/<dataset>/<exp>/test_YYYYmmdd_HHMMSS/`.

**License**
See `LICENSE`.
