
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal/efficient DDGAN inference script that shares the SAME CLI as training.
- Controls:
    * Number of samples to generate with --eval_n_vols
    * Generation batch size via --batch_size
- Outputs:
    * 6x6 grids of evenly-spaced slices from TWO samples for each axis (x/y/z)
    * Intensity histogram overlay for the same two samples
- Checkpoints:
    * Looks under ./saved_info/dd_gan/{dataset}/{exp}/ for the newest netG_*.pth,
      falling back to content.pth (netG_dict) if none found.
"""

import argparse
import os, sys, glob, time, math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision

# Ensure we can import from the directory that contains train_ddgan.py
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Import the same parser and core utilities from the training script
from test_train_ddgan import (
    get_models,
    PosteriorCoefficients,
    create_random_3d_noise,
    sample_posterior,
)

def _map_to_display_np(grid_t: torch.Tensor) -> np.ndarray:
    """Tensor in [-1,1] -> numpy array in [0,1] suitable for imshow."""
    t = grid_t.clone().clamp_(-1, 1)
    t = (t + 1.0) * 0.5
    if t.dim() == 3:
        # (C,H,W) -> (H,W,C)
        t = t.detach().cpu().permute(1, 2, 0)
    elif t.dim() == 4:
        # grid image from make_grid: (C,H,W)
        t = t.detach().cpu().permute(1, 2, 0)
    arr = t.numpy()
    if arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr

def _find_checkpoint(exp_path: Path, epoch: int = None):
    """Pick a specific netG_{epoch}.pth or newest netG_*.pth in exp_path, or fallback to content.pth.
    
    Args:
        exp_path: Path to experiment directory
        epoch: Optional specific epoch number to load. If None, uses latest.
    """
    if epoch is not None:
        # Look for specific epoch
        target = exp_path / f"netG_{epoch}.pth"
        if target.exists():
            return target, 'netG'
        raise FileNotFoundError(f"Checkpoint for epoch {epoch} not found at {target}")
    
    # No specific epoch requested - find latest
    candidates = list(sorted(exp_path.glob("netG_*.pth")))
    if candidates:
        return candidates[-1], 'netG'
        
    # Fallback to full checkpoint
    content = exp_path / 'content.pth'
    if content.exists():
        return content, 'content'
    
    raise FileNotFoundError(f"No checkpoint found under {exp_path}. Expected netG_*.pth or content.pth.")

@torch.no_grad()
def _sample_volumes(args, device, netG, pos_coeff, n: int, bs: int):
    """Generate n volumes in batches of bs using the standard diffusion loop."""
    vols = []
    remaining = n
    while remaining > 0:
        b = min(bs, remaining)
        x = create_random_3d_noise(b, args.num_channels, args.image_size, args.image_size, args.image_size, device)
        for i in reversed(range(args.num_timesteps)):
            t = torch.full((b,), i, dtype=torch.int64, device=device)
            z = torch.randn(b, args.nz, device=device)
            x0_pred = netG(x, t, z)
            x = sample_posterior(pos_coeff, x0_pred, x, t).detach()
        vols.append(x)  # (b, C, D, H, W)
        remaining -= b
    return torch.cat(vols, dim=0)

def _even_indices(n, k):
    if k <= 1:
        return torch.tensor([n // 2], dtype=torch.long)
    idx = torch.linspace(0, n - 1, steps=min(k, n)).long()
    return idx

def _slice_grid(volume: torch.Tensor, axis: int, S: int = 36, nrow: int = 6):
    """Return a 6x6 grid image (as a tensor) of S evenly-spaced slices along `axis`.
    volume: (C, D, H, W) with values in [-1,1].
    axis: 1->D (x/depth), 2->H (y/height), 3->W (z/width).
    """
    assert volume.dim() == 4
    C, D, H, W = volume.shape
    dim_size = volume.shape[axis]
    idx = _even_indices(dim_size, S)
    # Gather slices as (S, 1, H, W)
    slices = []
    for i in idx.tolist():
        if axis == 1:  # depth
            sl = volume[:, i, :, :]         # (C,H,W)
        elif axis == 2:  # height
            sl = volume[:, :, i, :]         # (C,W,D) after? we want (C,H,W) so keep orientation consistent
            sl = sl                          # already (C, W, D)?? Actually for axis=2 shape is (C, D, W)
            sl = volume[:, :, i, :]          # (C, D, W)
            # To keep a (H,W) like view, transpose to (C, W, D) then rotate; but simpler: just permute to (C, D, W)-> treat D as H.
            sl = sl
        elif axis == 3:  # width
            sl = volume[:, :, :, i]         # (C,D,H)
        # For robust visualization, convert any (C,X,Y) to (1,X,Y) by taking channel 0 or mean across channels
        if sl.dim() == 3:
            if C == 1:
                sl = sl[0:1, ...]
            else:
                sl = sl.mean(dim=0, keepdim=True)
        slices.append(sl)
    stack = torch.stack(slices, dim=0)  # (S, 1, H, W) but for axis 2/3 H/W might differ; torchvision can handle rectangular images
    grid = torchvision.utils.make_grid(stack, nrow=nrow, normalize=False, padding=1)  # keep in [-1,1]
    return grid

def _save_grid_pair(vol_a, vol_b, out_path: Path, axis_name: str, axis_dim: int):
    grid_a = _slice_grid(vol_a, axis_dim, S=36, nrow=6)
    grid_b = _slice_grid(vol_b, axis_dim, S=36, nrow=6)
    # Create a side-by-side figure (two panels)
    fig = plt.figure(figsize=(12, 6))
    arr_a = _map_to_display_np(grid_a)
    arr_b = _map_to_display_np(grid_b)
    # Panel A
    ax1 = fig.add_subplot(1, 2, 1)
    if arr_a.ndim == 2:
        ax1.imshow(arr_a, cmap='gray', vmin=0, vmax=1)
    else:
        ax1.imshow(arr_a)
    ax1.set_title(f"Sample A — {axis_name}")
    ax1.axis('off')
    # Panel B
    ax2 = fig.add_subplot(1, 2, 2)
    if arr_b.ndim == 2:
        ax2.imshow(arr_b, cmap='gray', vmin=0, vmax=1)
    else:
        ax2.imshow(arr_b)
    ax2.set_title(f"Sample B — {axis_name}")
    ax2.axis('off')
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def _save_hist_pair(vol_a, vol_b, out_path: Path, bins: int = 256):
    a = vol_a.detach().cpu().flatten().numpy()
    b = vol_b.detach().cpu().flatten().numpy()
    fig = plt.figure(figsize=(6, 4))
    plt.hist(a, bins=bins, range=(-1, 1), alpha=0.6, label='Sample A', density=True)
    plt.hist(b, bins=bins, range=(-1, 1), alpha=0.6, label='Sample B', density=True)
    plt.xlabel('Intensity [-1, 1]')
    plt.ylabel('Density')
    plt.title('Voxel Intensity Histogram — Two Samples')
    plt.legend()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def main():
    def add_bool_arg(parser, name, default, help_text):
        """
        Creates --<name> / --no-<name> flags that set a boolean with a default.
        Example: add_bool_arg(p, "use_sn_D", True, "Apply Spectral Norm to D.")
        """
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f'--{name}', dest=name, action='store_true', help=help_text + f' (default: {"on" if default else "off"})')
        group.add_argument(f'--no-{name}', dest=name, action='store_false', help=f'Disable: {help_text}')
        parser.set_defaults(**{name: default})
        return group

    def build_argparser():
        p = argparse.ArgumentParser('DDGAN parameters (clean 2025)', formatter_class=argparse.ArgumentDefaultsHelpFormatter)

        g = p.add_argument_group('Run / Logging')
        g.add_argument('--exp', type=str, default='bentheimer_exp', help='Experiment name; used in comet logging/checkpoints.')
        g.add_argument('--seed', type=int, default=1024, help='Random seed.')
        add_bool_arg(g, 'deterministic', False, 'Enable deterministic/cuDNN-safe ops (slower).')

        g.add_argument('--dataset', type=str, default='2d3d_gen', help='Dataset id/folder label; affects saved checkpoints & misc.')
        g.add_argument('--image_size', type=int, default=64, help='Square crop size (pixels).')
        g.add_argument('--num_channels', type=int, default=1, help='Image channels (1=grayscale).')
        add_bool_arg(g, 'centered', True, 'Scale inputs to [-1, 1]. If off, assumes [0, 1].')

        g.add_argument('--nz', type=int, default=100, help='Latent z dimensionality for the diffusion process.')
        g.add_argument('--t_emb_dim', type=int, default=256, help='Time-embedding dimension (used in G and D blocks).')
        add_bool_arg(g, 'conditional', True, 'Generator enables noise/time conditioning.')
        g.add_argument('--embedding_type', type=str, default='positional', choices=['positional', 'fourier'], help='Generator time embedding type.')
        g.add_argument('--fourier_scale', type=float, default=16.0, help='Generator fourier embedding scale (if fourier).')
        g.add_argument('--z_emb_dim', type=int, default=128, help='Generator dimensionality of z embedding for conditioning.')
        add_bool_arg(g, 'use_checkpoint', 16, 'G uses gradient checkpointing to save memory.')
        g.add_argument('--dropout', type=float, default=0.0, help='G dropout in ResNet blocks.')
        g.add_argument('--lr_g', type=float, default=2e-4, help='Generator learning rate.')
        g.add_argument('--lr_d', type=float, default=1e-5, help='Discriminator learning rate (TTUR).')
        g.add_argument('--beta1', type=float, default=0.5, help='Adam β1.')
        g.add_argument('--beta2', type=float, default=0.9, help='Adam β2.')
        g.add_argument('--num_epoch', type=int, default=1200, help='Max training epochs.')

        g.add_argument('--num_channels_dae', type=int, default=16, help='G: initial channels in denoising backbone.')
        g.add_argument('--ch_mult', nargs='+', type=int, default=[1, 2, 2, 4], help='G per-stage channel multipliers.')
        g.add_argument('--num_res_blocks', type=int, default=2, help='G ResNet blocks per resolution stage.')
        g.add_argument('--attn_resolutions', nargs='+', type=int, default=[16], help='G resolutions (px) with self-attention.')
        g.add_argument('--n_mlp', type=int, default=3, help='number of mlp layers for z')
        add_bool_arg(g, 'resamp_with_conv', True, 'G uses conv-based up/downsampling.')
        add_bool_arg(g, 'fir', False, 'G uses FIR up/downsampling kernels.')
        g.add_argument('--fir_kernel', nargs='+', type=int, default=[1, 3, 3, 1], help='FIR kernel coefficients (if --fir).')
        add_bool_arg(g, 'skip_rescale', True, 'G skip-rescale trick for residual blocks.')
        g.add_argument('--resblock_type', type=str, default='biggan', choices=['biggan', 'ddpm'], help='G residual block style.')
        g.add_argument('--progressive', type=str, default='none', choices=['none', 'output_skip', 'residual'], help='G progressive output type.')
        g.add_argument('--progressive_input', type=str, default='residual', choices=['none', 'input_skip', 'residual'], help='G progressive input type.')
        g.add_argument('--progressive_combine', type=str, default='sum', choices=['sum', 'cat'], help='G: how to combine progressive paths.')
        add_bool_arg(g, 'not_use_tanh', True, 'G removes final tanh (linear output); clamp only when saving.')
        g.add_argument('--ngf', type=int, default=64, help='[D ONLY] Base channel multiplier for discriminator.')
        add_bool_arg(g, 'use_sn_D', True, 'Apply Spectral Normalization to all Conv/Linear in D.')
        add_bool_arg(g, 'predict_plane', False, 'Add plane prediction output in D (auxiliary head).')
        g.add_argument('--num_timesteps', type=int, default=10, help='Number of diffusion steps (T).')
        g.add_argument('--schedule', type=str, default='cosine', choices=['vp', 'geometric', 'cosine'], help='Diffusion noise schedule.')
        g.add_argument('--beta_min', type=float, default=0.1, help='Diffusion β_min (VP/geometric).')
        g.add_argument('--beta_max', type=float, default=20.0, help='Diffusion β_max (VP/geometric).')
        g.add_argument('--batch_size', type=int, default=2, help='Nominal batch size (slice loader may override).')
        g.add_argument('--eval_n_vols', type=int, default=150, help='Volumes to generate for eval/plots.')

        return p

    args = build_argparser().parse_args()

    # Where outputs go
    exp_root = Path(f"./saved_info/dd_gan/{args.dataset}") / args.exp
    out_dir = exp_root / f"test_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Build models with the same factory
    netG, optG, schedulerG, scalerG, netD, optD, scalerD, schedulerD = get_models(args, device)
    netG.eval()  # inference
    # Load the best/latest G weights
    ckpt_path, kind = _find_checkpoint(exp_root, epoch=args.use_checkpoint)
    if kind == 'netG':
        state = torch.load(ckpt_path, map_location=device)
        netG.load_state_dict(state)
        print(f"Loaded G weights: {ckpt_path}")
    else:
        state = torch.load(ckpt_path, map_location=device)
        netG.load_state_dict(state['netG_dict'])
        print(f"Loaded content.pth (G dict) from: {ckpt_path}")

    # Diffusion posterior coefficients
    pos_coeff = PosteriorCoefficients(args, device)

    # How many samples & batch size — reuse SAME flags:
    num_samples = int(getattr(args, 'eval_n_vols', 2))
    gen_bs = int(getattr(args, 'batch_size', 8))
    if num_samples < 2:
        raise ValueError("Please set --eval_n_vols >= 2 so we can compare two samples.")
    print(f"Generating {num_samples} volume(s) in batches of {gen_bs}...")

    with torch.no_grad():
        vols = _sample_volumes(args, device, netG, pos_coeff, n=num_samples, bs=gen_bs)  # (N,C,D,H,W)

    # Select two samples (first two)
    vol_a = vols[0]  # (C,D,H,W)
    vol_b = vols[1]

    # Save slice grids for x/y/z directions
    _save_grid_pair(vol_a, vol_b, out_dir / 'compare_slices_depth_x.png',  'Depth (X axis)',   axis_dim=1)
    _save_grid_pair(vol_a, vol_b, out_dir / 'compare_slices_height_y.png', 'Height (Y axis)',  axis_dim=2)
    _save_grid_pair(vol_a, vol_b, out_dir / 'compare_slices_width_z.png',  'Width (Z axis)',   axis_dim=3)

    # Save intensity histogram
    _save_hist_pair(vol_a, vol_b, out_dir / 'compare_histogram.png', bins=256)

    # Also save individual volumes as torch tensors for downstream analysis
    torch.save(vol_a.cpu(), out_dir / 'sample_A.pt')
    torch.save(vol_b.cpu(), out_dir / 'sample_B.pt')

    # Quick thumbs
    def _save_one_thumb(vol, name):
        # central 36 slices from depth
        C, D, H, W = vol.shape
        idx = _even_indices(D, 36)
        stack = torch.stack([vol[:, i, :, :] for i in idx.tolist()], dim=0)  # (S,C,H,W)
        grid = torchvision.utils.make_grid(stack, nrow=6, normalize=False, padding=1)
        arr = _map_to_display_np(grid)
        fig = plt.figure(figsize=(6, 6))
        if arr.ndim == 2: plt.imshow(arr, cmap='gray', vmin=0, vmax=1)
        else: plt.imshow(arr)
        plt.axis('off')
        fig.savefig(out_dir / name, dpi=200, bbox_inches='tight')
        plt.close(fig)
    _save_one_thumb(vol_a, 'sample_A_depth_thumb.png')
    _save_one_thumb(vol_b, 'sample_B_depth_thumb.png')

    # save the total data
    torch.save(vols.cpu(), out_dir / 'all_samples.pt')
    print(f"Saved all samples of shape {vols.shape} to: {out_dir / 'all_samples.pt'}")

    print(f"Done. Outputs saved to: {out_dir}")

if __name__ == '__main__':
    main()

