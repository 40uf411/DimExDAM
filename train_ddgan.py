import os
import tempfile

# Create custom temp directories
custom_temp_dir = os.path.abspath("./temp")
comet_cache_dir = os.path.abspath("./.comet-cache")
comet_offline_dir = os.path.abspath("./.comet-offline")

# Create all directories if they don't exist
for directory in [custom_temp_dir, comet_cache_dir, comet_offline_dir]:
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

# Set environment variables
os.environ['DISABLE_FUSED_ACT'] = '1'
os.environ['DISABLE_CUSTOM_UPFIRDN'] = '1'

os.environ["TMPDIR"] = custom_temp_dir
os.environ["TEMP"] = custom_temp_dir
os.environ["TMP"] = custom_temp_dir

# Force Python's tempfile module to use our directory
tempfile.tempdir = custom_temp_dir

# Set Comet.ml specific environment variables
os.environ["COMET_API_KEY"] = "lSTeuxfDnMITPnT8IFHY2fyWt"
os.environ["COMET_PROJECT"] = "2d3d-1disc"
os.environ["COMET_WORKSPACE"] = "40uf411"
os.environ["COMET_CACHE_DIR"] = comet_cache_dir
os.environ["COMET_OFFLINE_DIRECTORY"] = comet_offline_dir

try:
    import comet_ml
    print(f"Using Comet.ml temp dir: {custom_temp_dir}")
    print(f"Using Comet.ml cache dir: {comet_cache_dir}")
    print(f"Using Comet.ml offline dir: {comet_offline_dir}")
except ImportError:
    print("Comet ML not installed. Please install with: pip install comet_ml")
    raise
from comet_ml.integration.pytorch import watch

import math
import random
import numpy as np
from contextlib import nullcontext
from glob import glob

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast
from torch.amp.grad_scaler import GradScaler
from tqdm.auto import tqdm
import torchvision
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import porespy as ps

# -------------------------------
# Project imports (expected available)
# -------------------------------
from datasets_prep.ms_dataset import SliceDataset
from score_sde.models.discriminator import Discriminator_small, Discriminator_medium, Discriminator_large
from score_sde.models.ncsnpp_generator_adagn import NCSNpp
from score_sde.models.utils import (
    extract_plane_slices_controlled,
    create_balanced_slice_indices,
    create_random_3d_noise,
)

# -------------------------------
# Comet helpers (assumed available in env)
# -------------------------------
import comet_ml

# ===============================================================
# Helpers (rewritten 2025)
# ===============================================================

def _var_func_vp(t: torch.Tensor, beta_min: float, beta_max: float) -> torch.Tensor:
    t = t.to(dtype=torch.float32)
    log_mean_coeff = -0.25 * t ** 2 * (beta_max - beta_min) - 0.5 * t * beta_min
    var = 1.0 - torch.exp(2.0 * log_mean_coeff)
    return var.clamp(0.0, 1.0)


def _var_func_geometric(t: torch.Tensor, beta_min: float, beta_max: float) -> torch.Tensor:
    t = t.to(dtype=torch.float32)
    return (beta_min * ((beta_max / beta_min) ** t)).clamp_min(1e-12)


def _alpha_bar_cosine(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    t = t.to(dtype=torch.float32)
    f = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    return (f / f[0]).clamp_min(1e-12)


def get_sigma_schedule(args, device: torch.device):
    """Return (sigmas, a_s, betas) as float32 tensors on device.
    schedule: 'vp' | 'geometric' | 'cosine'
    All are length T+1 (sentinel at index 0) so t and t+1 are safe.
    """
    T = int(args.num_timesteps)
    beta_min = float(args.beta_min)
    beta_max = float(args.beta_max)
    schedule = getattr(args, 'schedule', 'vp')

    eps_small = 1e-3
    t = torch.linspace(0, 1, T + 1, device=device, dtype=torch.float32)
    t = t * (1.0 - eps_small) + eps_small

    if schedule == 'geometric':
        var = _var_func_geometric(t, beta_min, beta_max)
        alpha_bar = (1.0 - var).clamp_min(1e-12)
    elif schedule == 'cosine':
        alpha_bar = _alpha_bar_cosine(t)
    else:  # 'vp'
        var = _var_func_vp(t, beta_min, beta_max)
        alpha_bar = (1.0 - var).clamp_min(1e-12)

    betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1]).clamp_min(1e-12)
    first = torch.tensor([1e-8], device=device, dtype=torch.float32)
    betas = torch.cat([first, betas], dim=0).to(torch.float32).clamp(min=1e-8, max=0.999)

    sigmas = torch.sqrt(betas)
    a_s = torch.sqrt(1.0 - betas)
    return sigmas, a_s, betas


def expand_t(coeff_1d: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    assert t.dim() == 1 and coeff_1d.dim() == 1
    vals = coeff_1d.index_select(0, t.to(coeff_1d.device))  # [B]
    view_shape = [vals.shape[0]] + [1] * (like.dim() - 1)
    return vals.view(*view_shape).to(dtype=like.dtype, device=like.device)


class DiffusionCoefficients(nn.Module):
    def __init__(self, args, device: torch.device):
        super().__init__()
        with torch.no_grad():
            sigmas, a_s, betas = get_sigma_schedule(args, device)
            self.register_buffer('sigmas', sigmas)
            self.register_buffer('a_s', a_s)
            self.register_buffer('betas', betas)
            a_s_cum = torch.cumprod(self.a_s, dim=0)
            self.register_buffer('a_s_cum', a_s_cum)
            sigmas_cum = torch.sqrt((1.0 - a_s_cum**2).clamp_min(1e-12))
            self.register_buffer('sigmas_cum', sigmas_cum)
            a_s_prev = self.a_s.clone(); a_s_prev[-1] = 1.0
            self.register_buffer('a_s_prev', a_s_prev)


class PosteriorCoefficients(nn.Module):
    def __init__(self, args, device: torch.device):
        super().__init__()
        with torch.no_grad():
            _, _, betas_full = get_sigma_schedule(args, device)
            betas = betas_full.to(torch.float32)[1:]
            alphas = (1.0 - betas).clamp_min(1e-12)
            alphas_cum = torch.cumprod(alphas, dim=0)
            alphas_cum_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cum[:-1]], dim=0)

            posterior_variance = betas * (1.0 - alphas_cum_prev) / (1.0 - alphas_cum)
            posterior_log_variance_clipped = torch.log(posterior_variance.clamp_min(1e-20))
            sqrt_alphas_cum = torch.sqrt(alphas_cum)
            sqrt_recip_alphas_cum = torch.rsqrt(alphas_cum)
            sqrt_recipm1_alphas_cum = torch.sqrt((1.0 / alphas_cum) - 1.0)

            pmc1 = betas * torch.sqrt(alphas_cum_prev) / (1.0 - alphas_cum)
            pmc2 = (1.0 - alphas_cum_prev) * torch.sqrt(alphas) / (1.0 - alphas_cum)

            self.register_buffer('betas', betas)
            self.register_buffer('alphas', alphas)
            self.register_buffer('alphas_cumprod', alphas_cum)
            self.register_buffer('alphas_cumprod_prev', alphas_cum_prev)
            self.register_buffer('posterior_variance', posterior_variance)
            self.register_buffer('posterior_log_variance_clipped', posterior_log_variance_clipped)
            self.register_buffer('sqrt_alphas_cumprod', sqrt_alphas_cum)
            self.register_buffer('sqrt_recip_alphas_cumprod', sqrt_recip_alphas_cum)
            self.register_buffer('sqrt_recipm1_alphas_cumprod', sqrt_recipm1_alphas_cum)
            self.register_buffer('posterior_mean_coef1', pmc1)
            self.register_buffer('posterior_mean_coef2', pmc2)


def q_sample(coeff: DiffusionCoefficients, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(x0)
    a_bar = expand_t(coeff.a_s_cum, t, x0)
    s_bar = expand_t(coeff.sigmas_cum, t, x0)
    return a_bar * x0 + s_bar * noise


def q_sample_pairs(coeff: DiffusionCoefficients, x0: torch.Tensor, t: torch.Tensor):
    eps_t = torch.randn_like(x0)
    x_t = q_sample(coeff, x0, t, noise=eps_t)
    eps_tp1 = torch.randn_like(x0)
    a = expand_t(coeff.a_s, t + 1, x_t)
    s = expand_t(coeff.sigmas, t + 1, x_t)
    x_tp1 = a * x_t + s * eps_tp1
    return x_t, x_tp1


def sample_posterior(coeff: PosteriorCoefficients, x0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    mean = expand_t(coeff.posterior_mean_coef1, t, x_t) * x0 + \
           expand_t(coeff.posterior_mean_coef2, t, x_t) * x_t
    if deterministic:
        return mean
    noise = torch.randn_like(x_t)
    nz = (t != 0).to(x_t.dtype).view(-1, *([1] * (x_t.dim() - 1)))
    std = torch.exp(0.5 * expand_t(coeff.posterior_log_variance_clipped, t, x_t))
    return mean + nz * std * noise


def sample_from_model_3d(coeff: PosteriorCoefficients, generator: nn.Module, n_time: int, x_init: torch.Tensor, nz: int, t_stride: int = 1, reuse_z: bool = True, amp_enabled: bool = True, tanh_temp: float = 1.0) -> torch.Tensor:
    x = x_init
    device = x.device
    autocast_ctx = autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled and device.type == 'cuda')
    with torch.no_grad(), autocast_ctx:
        if reuse_z:
            z = torch.randn(x.size(0), nz, device=device)
        for i in range(n_time - 1, -1, -t_stride):
            t = torch.full((x.size(0),), i, dtype=torch.int64, device=device)
            if not reuse_z:
                z = torch.randn(x.size(0), nz, device=device)
            x0 = generator(x, t, z, tanh_temp)
            x = sample_posterior(coeff, x0, x, t)
    return x.detach()


def get_models(args, device: torch.device):
    import torch.optim as optim

    netG = NCSNpp(args).to(device)
    act = nn.LeakyReLU(0.2)
    if args.image_size < 32:
        netD = Discriminator_small(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=act, use_sn_D=args.use_sn_D)
    elif args.image_size < 63:
        netD = Discriminator_medium(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=act, use_sn_D=args.use_sn_D)
    else:
        netD = Discriminator_large(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=act, use_sn_D=args.use_sn_D)
    netD = netD.to(device)

    optG = optim.Adam(netG.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2), weight_decay=getattr(args, 'wd_g', 0.0))
    optD = optim.Adam(netD.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2), weight_decay=getattr(args, 'wd_d', 0.0))

    scalerG = GradScaler()
    scalerD = GradScaler()

    schedulerG = torch.optim.lr_scheduler.CosineAnnealingLR(optG, args.num_epoch, eta_min=1e-5)
    schedulerD = torch.optim.lr_scheduler.CosineAnnealingLR(optD, args.num_epoch, eta_min=1e-5)

    warmup_steps = int(getattr(args, 'warmup_steps', 0))
    if warmup_steps > 0:
        def _warm(step):
            return min(1.0, (step + 1) / warmup_steps)
        schedulerG = torch.optim.lr_scheduler.SequentialLR(
            optG, [torch.optim.lr_scheduler.LambdaLR(optG, _warm), schedulerG], milestones=[warmup_steps]
        )
        schedulerD = torch.optim.lr_scheduler.SequentialLR(
            optD, [torch.optim.lr_scheduler.LambdaLR(optD, _warm), schedulerD], milestones=[warmup_steps]
        )

    return netG, optG, schedulerG, scalerG, netD, optD, scalerD, schedulerD


def save_images_grid(images, filename: str = "tmp.png", nrow: int = 8):
    images = images.detach().cpu()
    if images.dim() == 3:
        images = images.unsqueeze(1)
    grid = torchvision.utils.make_grid(images, nrow=nrow, normalize=True)
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    torchvision.utils.save_image(grid, filename)


def get_model_grad_stats(model: nn.Module):
    total_sq = 0.0
    per_layer = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        gn = g.norm(2).item()
        total_sq += gn * gn
        parts = name.split('.')
        key = '.'.join(parts[:-1]) if len(parts) > 1 else parts[0]
        per_layer.setdefault(key, []).append(gn)
    global_l2 = math.sqrt(total_sq)
    layer_norms = {k: sum(v) / max(1, len(v)) for k, v in per_layer.items()}
    return global_l2, layer_norms


def log_comet_metrics(experiment, metrics: dict, step: int):
    if experiment:
        for k, v in metrics.items():
            experiment.log_metric(k, v, step=step)


def log_comet_gradients(experiment, models: dict, step: int):
    if experiment:
        for name, model in models.items():
            g_l2, layer = get_model_grad_stats(model)
            experiment.log_metric(f"{name}_grad_l2_step", g_l2, step=step)
            for layer_name, norm in list(layer.items())[:16]:
                experiment.log_metric(f"{name}/{layer_name}_grad_mean_step", norm, step=step)


def to_numpy(x):
    return x.detach().numpy()

# --- tiny helper: tensor (C,H,W) or grid in [-1,1] -> numpy in [0,1] ---
def _to_display_np(t: torch.Tensor) -> np.ndarray:
    # t: (C,H,W) in [-1,1]
    t = t.clamp_(-1, 1)
    t = (t + 1.0) * 0.5                      # now [0,1]
    t = t.detach().cpu().permute(1, 2, 0)    # (H,W,C)
    arr = t.numpy()
    if arr.shape[2] == 1:
        return arr.squeeze(2)                # (H,W) for gray imshow
    return arr                               # (H,W,3) for RGB imshow


def log_preview_real_images(experiment, x_loader, y_loader, z_loader,
                        exp_path, epoch, _apply_low_pass_on_reals, args,
                        nrow: int = 6, dpi: int = 350):
    """Show 6×6 grids for x/y/z with a fixed mapping [-1,1]->[0,1]."""
    try:
        fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(8, 12))
        for ax, (ld, tag) in zip(axes, [(x_loader,'x'), (y_loader,'y'), (z_loader,'z')]):
            batch = next(iter(ld))
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            imgs = batch[: min(nrow*nrow, batch.size(0))].to(torch.float32)
            # if you want to visualize after low-pass, keep the next line; otherwise use imgs
            real_imgs = _apply_low_pass_on_reals(imgs, epoch, args)

            # make_grid WITHOUT per-image normalization; we control scale globally
            grid = torchvision.utils.make_grid(real_imgs, nrow=nrow, normalize=False, padding=1)
            arr = _to_display_np(grid)
            if arr.ndim == 2:
                ax.imshow(arr, cmap='gray', vmin=0, vmax=1)
            else:
                ax.imshow(arr)  # already [0,1]
            ax.set_title(f"Real preview ({tag}) — {nrow}×{nrow}", fontsize=11)
            ax.axis('off')

        plt.tight_layout(pad=0.2, h_pad=0.35)
        path = f"{exp_path}/preview_epoch_{epoch}.png"
        plt.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        try:
            experiment.log_image(path, name=f"img_real_preview_epoch_{epoch}")
        except Exception:
            pass
    except StopIteration:
        pass


def log_comet_grid_samples(args, experiment, device, exp_path: str,
                                netG: nn.Module, pos_coeff: PosteriorCoefficients,
                                epoch: int, S: int = 36, nrow: int = 6, dpi: int = 350):
    """
    For each generated volume, save THREE images (depth/height/width),
    each as a 6×6 grid of evenly spaced slices. Fixed [-1,1]->[0,1] mapping.
    """
    with torch.no_grad():
        x0 = create_random_3d_noise(
            args.generated_images, args.num_channels,
            args.image_size, args.image_size, args.image_size, device
        )
        fake = sample_from_model_3d(
            pos_coeff, netG, args.num_timesteps, x0, args.nz,
            t_stride=1, reuse_z=True, amp_enabled=True, tanh_temp=float(getattr(args, 'tanh_temp', 1.0))
        )

        BS = min(args.generated_images, 4)
        S = int(S)

        for i in range(BS):
            vol = fake[i]  # (C,D,H,W)
            for axis_name, dim in (("depth",1), ("height",2), ("width",3)):
                dim_size = vol.shape[dim]
                s = min(S, dim_size)
                idx = torch.linspace(0, dim_size-1, s, device=vol.device).long()
                slices = []
                for j in range(s):
                    if dim == 1:   s2d = vol[:, idx[j], :, :]
                    elif dim == 2: s2d = vol[:, :, idx[j], :]
                    else:          s2d = vol[:, :, :, idx[j]]
                    slices.append(s2d)

                grid = torchvision.utils.make_grid(slices, nrow=nrow, normalize=False, padding=1)
                arr = _to_display_np(grid)

                fig, ax = plt.subplots(figsize=(8, 4.2))
                if arr.ndim == 2:
                    ax.imshow(arr, cmap='gray', vmin=0, vmax=1)
                else:
                    ax.imshow(arr)
                ax.set_title(f"{axis_name} slices (6×6)", fontsize=11)
                ax.axis('off')
                plt.tight_layout(pad=0.2)

                path = f"{exp_path}/gen_sample_{i}_epoch_{epoch}_{axis_name}.png"
                plt.savefig(path, dpi=dpi, bbox_inches='tight')
                plt.close(fig)
                try:
                    experiment.log_image(path, name=f"img_{axis_name}_sample_{i}_epoch_{epoch}")
                except Exception:
                    pass

def log_forward_vs_reverse_trajectory(
    args,
    experiment,
    device,
    exp_path: str,
    netG: nn.Module,
    coeff,
    pos_coeff,
    real_loader,
    epoch: int,
    axis: int = 0,   # 0=x, 1=y, 2=z slice direction
    dpi: int = 350
):
    """
    2×(T+1) plot:

    Row 1: REAL forward NOISING trajectory
           x0 → q(x1|x0) → ... → q(xT|x0)

    Row 2: GENERATED reverse DENOISING trajectory
           xT → G → ... → x0

    This is the correct diffusion diagnostic you asked for.
    """

    T = args.num_timesteps

    # ------------------------------------------------------------
    # 1. Load ONE real 2D image
    # ------------------------------------------------------------
    try:
        batch = next(iter(real_loader))
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        x_real2d = batch[0:1].to(device)  # (1,1,H,W)
    except StopIteration:
        print("[WARN] Could not fetch real batch.")
        return

    # ------------------------------------------------------------
    # 2. REAL forward NOISING (2D → 2D)
    # ------------------------------------------------------------
    real_forward = [x_real2d.clone()]
    for t in range(T):
        t_vec = torch.full((1,), t, dtype=torch.int64, device=device)
        x_noisy = q_sample(coeff, x_real2d, t_vec)
        real_forward.append(x_noisy.clone())

    # ------------------------------------------------------------
    # 3. PURE GENERATION: reverse DENOISING in 3D
    # ------------------------------------------------------------
    x = create_random_3d_noise(
        1, args.num_channels,
        args.image_size, args.image_size, args.image_size,
        device
    )

    z = torch.randn(1, args.nz, device=device)
    gen_reverse = [x.clone()]

    for t in reversed(range(T)):
        t_vec = torch.full((1,), t, dtype=torch.int64, device=device)
        x0_pred = netG(x, t_vec, z, float(getattr(args, "tanh_temp", 1.0)))
        x = sample_posterior(pos_coeff, x0_pred, x, t_vec)
        gen_reverse.append(x.clone())

    gen_reverse = gen_reverse[::-1]  # x0 ... xT

    # ------------------------------------------------------------
    # 4. Extract consistent 2D slices from 3D generation
    # ------------------------------------------------------------
    def pick_slice(vol):
        if axis == 0:
            return vol[:, :, vol.shape[2] // 2, :, :]
        elif axis == 1:
            return vol[:, :, :, vol.shape[3] // 2, :]
        else:
            return vol[:, :, :, :, vol.shape[4] // 2]

    gen_slices = [pick_slice(v)[0] for v in gen_reverse]

    # ------------------------------------------------------------
    # 5. Plot 2×(T+1)
    # ------------------------------------------------------------
    fig, axes = plt.subplots(2, T+1, figsize=(2.8*(T+1), 5))

    for i in range(T+1):

        # ----- REAL FORWARD -----
        arr_r = _to_display_np(real_forward[i][0])
        axes[0, i].imshow(arr_r, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"t={i}", fontsize=9)
        if i == 0:
            axes[0, i].set_ylabel("REAL forward noise", fontsize=11)
        axes[0, i].axis("off")

        # ----- GENERATED REVERSE -----
        arr_g = _to_display_np(gen_slices[i])
        axes[1, i].imshow(arr_g, cmap="gray", vmin=0, vmax=1)
        if i == 0:
            axes[1, i].set_ylabel("Generated reverse", fontsize=11)
        axes[1, i].axis("off")

    plt.tight_layout(pad=0.25)

    # ------------------------------------------------------------
    # 6. SAVE & LOG
    # ------------------------------------------------------------
    path = f"{exp_path}/forward_vs_reverse_epoch_{epoch}.png"
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    if os.path.exists(path):
        try:
            experiment.log_image(path, name=f"forward_vs_reverse_epoch_{epoch}")
            print(f"[INFO] Logged forward vs reverse trajectory at epoch {epoch}")
        except Exception as e:
            print(f"[WARN] Comet logging failed: {e}")
    else:
        print("[ERROR] Trajectory image was NOT saved.")


def log_intensity_stats_and_plot(experiment,
                                 real_tensor: torch.Tensor,
                                 fake_tensor: torch.Tensor,
                                 exp_path: str,
                                 epoch: int,
                                 bins: int = 50,
                                 dpi: int = 350):
    """
    Compute mean/std of pixel/voxel intensities for REAL vs FAKE and
    save an overlaid histogram. Accepts 4D (B,C,H,W) or 5D (B,C,D,H,W).
    Assumes tensors in [-1,1].
    """
    with torch.no_grad():
        def _flatten(x: torch.Tensor) -> np.ndarray:
            return x.detach().to(torch.float32).cpu().view(-1).numpy()

        r = _flatten(real_tensor)
        f = _flatten(fake_tensor)
        mu_r, sd_r = float(r.mean()), float(r.std())
        mu_f, sd_f = float(f.mean()), float(f.std())

        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        # fixed range so comparisons are consistent
        ax.hist(r, bins=bins, range=(-1, 1), density=True, alpha=0.5, label=f"Real μ={mu_r:.3f}, σ={sd_r:.3f}")
        ax.hist(f, bins=bins, range=(-1, 1), density=True, alpha=0.5, label=f"Fake μ={mu_f:.3f}, σ={sd_f:.3f}")
        ax.set_title("Pixel intensity distribution — Real vs Fake", fontsize=12)
        ax.set_xlabel("Intensity ([-1,1])")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
        plt.tight_layout()

        path = f"{exp_path}/intensity_stats_epoch_{epoch}.png"
        plt.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        try:
            experiment.log_image(path, name=f"intensity_stats_epoch_{epoch}")
        except Exception:
            pass

        return (mu_r, sd_r), (mu_f, sd_f)


@torch.no_grad()
def structural_descriptors_compare(
    real_imgs: torch.Tensor,          # (N, H, H), values in [-1, 1]
    fake_vols: torch.Tensor,          # (M, H, H, H), values in [-1, 1]
    threshold: float = 0.0,           # binarization threshold in original range [-1, 1]
    vol_axis: int = 0,                # 0 => slice along x-axis (YZ planes)
    max_slices_per_volume = None,     # optionally subsample slices per volume
    show_shaded_std = True,
    chord_bins = np.arange(1, 64),    # bins for chord length distribution
    lineal_bins = 100,                # bins for lineal path distribution
    psd_bins = 10,                    # bins for pore size distribution
    tpc_bins = 100,                   # bins for two-point correlation
    exp_path = None,
    epoch = 0,
    experiment = None,
    **ps_kwargs                       # forwarded to porespy functions
):
    """
    Computes multiple structural descriptors for real 2D images and x-slices of 3D generated volumes,
    then displays all comparisons in a 2x2 subplot figure with KL, JS, and WD divergences for each.
    """
    
    # remove extra channel dimension
    if real_imgs.ndim == 4:
        real_imgs = real_imgs.squeeze(1)
    if fake_vols.ndim == 5:
        fake_vols = fake_vols.squeeze(1)

    # --- Move to CPU numpy ---
    real_np = real_imgs.detach().to("cpu").numpy()  # (N, H, H)
    fake_np = fake_vols.detach().to("cpu").numpy()  # (M, H, H, H)
    
    if real_np.ndim != 3:
        raise ValueError(f"real_imgs must be (N,H,H); got {real_np.shape}")
    if fake_np.ndim != 4:
        raise ValueError(f"fake_vols must be (M,H,H,H); got {fake_np.shape}")
    
    N, Hr, Wr = real_np.shape
    M, Dx, Hy, Hz = fake_np.shape
    
    # --- Build 2D slice stack from 3D fakes along the chosen axis ---
    spatial_sizes = [Dx, Hy, Hz]
    axis_size = spatial_sizes[vol_axis]
    

    if max_slices_per_volume is None or max_slices_per_volume >= axis_size:
        slice_indices = np.arange(axis_size)
    else:
        slice_indices = np.linspace(0, axis_size - 1, num=max_slices_per_volume, dtype=int)

    
    fake_slices = []
    for m in range(M):
        for i in slice_indices:
            if vol_axis == 0:
                sl = fake_np[m, i, :, :]
            elif vol_axis == 1:
                sl = fake_np[m, :, i, :]
            else:
                sl = fake_np[m, :, :, i]
            fake_slices.append(sl)
    
    fake_slices = np.stack(fake_slices, axis=0)  # (M * K, H, H)
    
    # --- Binarize: intensities [-1,1] -> boolean using threshold ---
    real_bin = real_np > threshold
    fake_bin = fake_slices > threshold

    # --- Helper functions for divergences ---
    def _align_and_normalize(x1, y1, x2, y2, eps=1e-12):
        """
        Align two 1D curves onto a common x-grid and normalize y to probability distributions.
        Handles non-identical x by interpolating both onto a shared linspace over the overlap.
        Negative/NaN/Inf values are made safe, and eps smoothing avoids log(0).
        """
        x1 = np.asarray(x1, dtype=float)
        x2 = np.asarray(x2, dtype=float)
        y1 = np.asarray(y1, dtype=float)
        y2 = np.asarray(y2, dtype=float)

        # Make finite and non-negative
        y1 = np.nan_to_num(y1, nan=0.0, posinf=0.0, neginf=0.0)
        y2 = np.nan_to_num(y2, nan=0.0, posinf=0.0, neginf=0.0)
        y1 = np.clip(y1, 0.0, None)
        y2 = np.clip(y2, 0.0, None)

        if np.allclose(x1, x2) and len(x1) == len(y1) == len(y2):
            x_common = x1.copy()
            p = y1.copy()
            q = y2.copy()
        else:
            xmin = max(np.min(x1), np.min(x2))
            xmax = min(np.max(x1), np.max(x2))
            if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax <= xmin:
                # Fallback: trim to min length, ignore x
                L = min(len(y1), len(y2))
                x_common = np.arange(L, dtype=float)
                p = y1[:L]
                q = y2[:L]
            else:
                L = min(len(y1), len(y2))
                L = max(L, 2)  # need at least two points for WD dx
                x_common = np.linspace(xmin, xmax, num=L)
                p = np.interp(x_common, x1, y1, left=0.0, right=0.0)
                q = np.interp(x_common, x2, y2, left=0.0, right=0.0)

        # Smoothing + normalization
        p = p + eps
        q = q + eps
        psum = p.sum()
        qsum = q.sum()
        if psum <= 0 or qsum <= 0:
            # Degenerate; avoid division by zero
            p = np.full_like(p, 1.0 / len(p))
            q = np.full_like(q, 1.0 / len(q))
        else:
            p = p / psum
            q = q / qsum
        return x_common, p, q

    def _kl_divergence(p, q):
        """KL(P||Q) in nats."""
        return float(np.sum(p * np.log(p / q)))

    def _js_divergence_bits(p, q):
        """JS divergence in bits (range [0,1] for base-2)."""
        m = 0.5 * (p + q)
        return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))

    def _wasserstein_1d(x, p, q):
        """
        1D Wasserstein-1 (Earth Mover's Distance) between discrete distributions p, q over positions x.
        Uses the integral of |CDF_p - CDF_q| over x via left Riemann sum over intervals.
        """
        idx = np.argsort(x)
        x = x[idx]
        p = p[idx]
        q = q[idx]
        Fp = np.cumsum(p)
        Fq = np.cumsum(q)
        dx = np.diff(x)
        if len(dx) == 0:
            return 0.0
        return float(np.sum(np.abs(Fp[:-1] - Fq[:-1]) * dx))

    # --- Helper function to compute descriptor statistics ---
    def compute_descriptor_stats(images_bool: np.ndarray, descriptor_func):
        """Compute descriptor for each 2D image, return statistics."""
        x_values = []
        y_values = []
        
        for im in images_bool:
            try:
                data = descriptor_func(im)
                if hasattr(data, 'L') and hasattr(data, 'pdf'):
                    # Chord length distribution returns L and pdf
                    x_values.append(np.asarray(data.L))
                    y_values.append(np.asarray(data.pdf))
                elif hasattr(data, 'bin_centers') and hasattr(data, 'pdf'):
                    # Lineal path distribution returns bin_centers and pdf
                    x_values.append(np.asarray(data.bin_centers))
                    y_values.append(np.asarray(data.pdf))
                elif hasattr(data, 'bin_centers') and hasattr(data, 'frequency'):
                    # Pore size distribution returns bin_centers and frequency
                    x_values.append(np.asarray(data.bin_centers))
                    y_values.append(np.asarray(data.frequency))
                elif hasattr(data, 'distance') and hasattr(data, 'correlation'):
                    # Two-point correlation returns distance and correlation
                    x_values.append(np.asarray(data.distance))
                    y_values.append(np.asarray(data.correlation))
                elif isinstance(data, np.ndarray):
                    # For simple array returns
                    x_values.append(np.arange(len(data)))
                    y_values.append(data)
                else:
                    print(f"Warning: Unknown data structure: {type(data)}, attributes: {dir(data)}")
                    continue
                    
            except Exception as e:
                print(f"Warning: Failed to compute descriptor for one image: {e}")
                continue
        
        if not x_values or not y_values:
            return None, None, None
        
        # Use the first x-axis as reference (they should all be the same)
        x_ref = x_values[0]
        
        # Stack y-values and compute statistics
        # Ensure all y-values have the same length
        min_len = min(len(y) for y in y_values)
        y_values_trimmed = [y[:min_len] for y in y_values]
        x_ref = x_ref[:min_len]
        
        y_stack = np.stack(y_values_trimmed, axis=0)
        return x_ref, y_stack.mean(axis=0), y_stack.std(axis=0)
    
    # --- Define descriptor functions ---
    def chord_length_func(im_bool):
        ch = ps.filters.apply_chords(im=im_bool)                                   # returns chords in that direction only
        return ps.metrics.chord_length_distribution(im=ch, bins=32)

    def lineal_path_func(im_bool):
        lp = ps.filters.distance_transform_lin(im_bool)  # full linear DT
        return ps.metrics.lineal_path_distribution(lp, bins=32)


    def pore_size_func(im_bool):
        lt = ps.filters.local_thickness(im_bool)  # radius map
        return ps.metrics.pore_size_distribution(im=lt, bins=psd_bins, log=False)

    def two_point_func(im):
        return ps.metrics.two_point_correlation(im, bins=tpc_bins)
    
    # --- Compute all descriptors ---
    chord_real = compute_descriptor_stats(real_bin, chord_length_func)
    chord_fake = compute_descriptor_stats(fake_bin, chord_length_func)
    
    lineal_real = compute_descriptor_stats(real_bin, lineal_path_func)
    lineal_fake = compute_descriptor_stats(fake_bin, lineal_path_func)
    
    psd_real = compute_descriptor_stats(real_bin, pore_size_func)
    psd_fake = compute_descriptor_stats(fake_bin, pore_size_func)
    
    tpc_real = compute_descriptor_stats(real_bin, two_point_func)
    tpc_fake = compute_descriptor_stats(fake_bin, two_point_func)
    
    # --- Create 2x2 subplot figure ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Structural Descriptors: Real vs Generated', fontsize=16, fontweight='bold')
    
    # Helper function to plot descriptor AND compute divergences
    def plot_descriptor(ax, real_data, fake_data, title, xlabel, ylabel, xlim_fraction=1.0):
        if real_data[0] is None or fake_data[0] is None:
            ax.text(0.5, 0.5, f'{title}\nData computation failed', 
                   ha='center', va='center', transform=ax.transAxes)
            return None
            
        x_real, y_real_mean, y_real_std = real_data
        x_fake, y_fake_mean, y_fake_std = fake_data
        
        # Truncate to show part for better visualization
        n_real = len(y_real_mean) // 2 if xlim_fraction == 0.5 else int(len(y_real_mean) * xlim_fraction)
        n_fake = len(y_fake_mean) // 2 if xlim_fraction == 0.5 else int(len(y_fake_mean) * xlim_fraction)
        n_real = max(n_real, 2)
        n_fake = max(n_fake, 2)

        x_r = x_real[:n_real]
        y_r_mean = y_real_mean[:n_real]
        y_r_std  = y_real_std[:n_real]
        x_f = x_fake[:n_fake]
        y_f_mean = y_fake_mean[:n_fake]
        y_f_std  = y_fake_std[:n_fake]

        # Compute divergences on aligned & normalized curves
        x_c, p, q = _align_and_normalize(x_r, y_r_mean, x_f, y_f_mean)
        kl = _kl_divergence(p, q)                 # nats
        js = _js_divergence_bits(p, q)            # bits
        wd = _wasserstein_1d(x_c, p, q)           # same units as x-axis

        # Plot curves (using original, not resampled)
        ax.plot(x_r, y_r_mean, 'b-', label=f'Real (N={real_bin.shape[0]})', linewidth=2)
        if show_shaded_std:
            ax.fill_between(x_r, y_r_mean - y_r_std, y_r_mean + y_r_std, alpha=0.2, color='blue')
        
        ax.plot(x_f, y_f_mean, 'r-', label=f'Generated (K={fake_bin.shape[0]})', linewidth=2)
        if show_shaded_std:
            ax.fill_between(x_f, y_f_mean - y_f_std, y_f_mean + y_f_std, alpha=0.2, color='red')
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nKL={kl:.3g} nats | JS={js:.3g} bits | WD={wd:.3g}", fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return {"KL_nats": kl, "JS_bits": js, "WD": wd}
    
    # --- Plot all descriptors & collect divergences ---
    div_chord = plot_descriptor(axes[0, 0], chord_real, chord_fake, 
                   'Chord Length Distribution', 'Chord Length (pixels)', 'PDF')
    
    div_lineal = plot_descriptor(axes[0, 1], lineal_real, lineal_fake, 
                   'Lineal Path Distribution', 'Path Length (pixels)', 'PDF')
    
    div_psd = plot_descriptor(axes[1, 0], psd_real, psd_fake, 
                   'Pore Size Distribution', 'Pore Size (pixels)', 'PDF', xlim_fraction=1.0)
    
    div_tpc = plot_descriptor(axes[1, 1], tpc_real, tpc_fake, 
                   'Two-Point Correlation', 'Distance (pixels)', 'Correlation', xlim_fraction=1.0)
    
    plt.tight_layout()
    
    path = f"{exp_path}/structural_descriptors_{epoch}.png"
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    try:
        experiment.log_image(path, name=f"structural_descriptors_{epoch}")
    except:
        pass
    # Return comprehensive statistics
    return {
        "chord_length": {
            "real": {"x": chord_real[0], "mean": chord_real[1], "std": chord_real[2]},
            "fake": {"x": chord_fake[0], "mean": chord_fake[1], "std": chord_fake[2]},
            "divergences": div_chord
        },
        "lineal_path": {
            "real": {"x": lineal_real[0], "mean": lineal_real[1], "std": lineal_real[2]},
            "fake": {"x": lineal_fake[0], "mean": lineal_fake[1], "std": lineal_fake[2]},
            "divergences": div_lineal
        },
        "pore_size": {
            "real": {"x": psd_real[0], "mean": psd_real[1], "std": psd_real[2]},
            "fake": {"x": psd_fake[0], "mean": psd_fake[1], "std": psd_fake[2]},
            "divergences": div_psd
        },
        "two_point_correlation": {
            "real": {"x": tpc_real[0], "mean": tpc_real[1], "std": tpc_real[2]},
            "fake": {"x": tpc_fake[0], "mean": tpc_fake[1], "std": tpc_fake[2]},
            "divergences": div_tpc
        },
        "metadata": {
            "real_count": int(real_bin.shape[0]),
            "fake_count": int(fake_bin.shape[0]),
            "threshold": threshold,
            "vol_axis": vol_axis
        },
        "fig": fig,
        "axes": axes
    }

# ===============================================================
# Training
# ===============================================================

def train(args):
    # Comet
    experiment = comet_ml.Experiment(project_name=os.environ.get("COMET_PROJECT"),
                                     workspace=os.environ.get("COMET_WORKSPACE"))
    experiment.log_parameters(vars(args))
    experiment.set_name(args.exp)

    # Seeding
    seed = int(getattr(args, 'seed', 42))
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(getattr(args, 'deterministic', False))
    torch.backends.cudnn.benchmark = not torch.backends.cudnn.deterministic

    # DataLoader seeding
    g_dl = torch.Generator(); g_dl.manual_seed(seed)
    def _worker_init_fn(worker_id):
        s = seed + worker_id
        random.seed(s); np.random.seed(s); torch.manual_seed(s)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Force positional time embeddings
    args.embedding_type = 'positional'

    # Paths
    parent_dir = f"./saved_info/dd_gan/{args.dataset}"
    exp_path = os.path.join(parent_dir, args.exp)
    os.makedirs(exp_path, exist_ok=True)

    # Datasets & loaders (batch per plane chosen to match fake slices per t)
    slices_per_sample = max(1, getattr(args, 'num_slices_per_direction', 8))
    slice_strategy = getattr(args, 'slice_sampling_strategy', 'stratified')
    d_steps = max(1, getattr(args, 'd_steps', 1))
    logit_clamp = getattr(args, 'logit_clamp', None)

    real_batch_size_per_plane = int(getattr(args, 'generated_images', 2)) * slices_per_sample

    x_dataset = SliceDataset(args.data_paths['x'], crop_size=args.image_size, crops_per_image=args.crops_per_image)
    y_dataset = SliceDataset(args.data_paths['y'], crop_size=args.image_size, crops_per_image=args.crops_per_image)
    z_dataset = SliceDataset(args.data_paths['z'], crop_size=args.image_size, crops_per_image=args.crops_per_image)

    def make_loader(ds):
        return DataLoader(
            ds,
            batch_size=real_batch_size_per_plane,
            shuffle=True,
            num_workers=0,
            persistent_workers=False,
            pin_memory=False,
            drop_last=True,
            worker_init_fn=_worker_init_fn,
            generator=g_dl,
        )

    x_loader, y_loader, z_loader = make_loader(x_dataset), make_loader(y_dataset), make_loader(z_dataset)

    # Previews
    try:
        for ld, tag in [(x_loader, 'x'), (y_loader, 'y'), (z_loader, 'z')]:
            batch = next(iter(ld))
            grid = torchvision.utils.make_grid(batch[:min(32, batch.size(0))], nrow=8, normalize=True)
            path = os.path.join(exp_path, f"preview_{tag}.png")
            torchvision.utils.save_image(grid, path)
            experiment.log_image(path, name=f"real_preview_{tag}")
    except StopIteration:
        pass

    # Models
    netG, optG, schedulerG, scalerG, netD, optD, scalerD, schedulerD = get_models(args, device)
    coeff = DiffusionCoefficients(args, device)
    pos_coeff = PosteriorCoefficients(args, device)

    # Two-phase threshold (Otsu if None)
    two_phase_threshold = getattr(args, 'two_phase_threshold', None)
    if two_phase_threshold is None:
        def _collect_pixels(loader, max_batches=4):
            vals = []
            it = iter(loader)
            for _ in range(max_batches):
                try:
                    imgs = next(it)
                except StopIteration:
                    break
                vals.append(imgs.flatten())
            return torch.cat(vals, dim=0) if vals else torch.empty(0)
        with torch.no_grad():
            px = _collect_pixels(x_loader); py = _collect_pixels(y_loader); pz = _collect_pixels(z_loader)
            pool = torch.cat([t for t in (px, py, pz) if t.numel() > 0], dim=0)
            if pool.numel() == 0:
                two_phase_threshold = 0.0
            else:
                nb = 256; hist = torch.histc(pool, bins=nb, min=-1.0, max=1.0)
                p = hist / hist.sum().clamp_min(1e-8)
                omega = torch.cumsum(p, dim=0)
                mu = torch.cumsum(p * torch.arange(nb, dtype=p.dtype), dim=0)
                mu_t = mu[-1]
                sigma_b = (mu_t * omega - mu)**2 / (omega * (1 - omega)).clamp_min(1e-8)
                idx = torch.argmax(sigma_b).item()
                two_phase_threshold = ((idx + 0.5) / nb) * 2.0 - 1.0

    # Real-time binary mask utilities
    @torch.no_grad()
    def _binary_mask(x):
        return (x < two_phase_threshold).to(torch.float32)

    @torch.no_grad()
    def _porosity_2d(imgs):
        b = (_binary_mask(imgs) == 1).sum(dim=(1, 2)) / imgs[0].numel(); return b

    @torch.no_grad()
    def _porosity_3d(vols):
        b = (_binary_mask(vols) == 1).sum(dim=(1, 2, 3)) / vols[0].numel(); return b

    # Persistent iters
    def _iter_wrap(loader):
        it = iter(loader)
        while True:
            try:
                yield next(it)
            except StopIteration:
                it = iter(loader)
                yield next(it)
    x_iter, y_iter, z_iter = _iter_wrap(x_loader), _iter_wrap(y_loader), _iter_wrap(z_loader)

    def _concat_and_shuffle(x_img, y_img, z_img, device):
        bx, by, bz = x_img.size(0), y_img.size(0), z_img.size(0)
        x_lab = torch.zeros(bx, dtype=torch.long, device=device)
        y_lab = torch.ones(by, dtype=torch.long, device=device)
        z_lab = torch.full((bz,), 2, dtype=torch.long, device=device)
        imgs = torch.cat([x_img, y_img, z_img], dim=0).to(device, non_blocking=True)
        labs = torch.cat([x_lab, y_lab, z_lab], dim=0)
        perm = torch.randperm(imgs.size(0), device=device)
        return imgs[perm], labs[perm]

    @torch.no_grad()
    def _gaussian_blur_2d(imgs: torch.Tensor, sigma: float, kmax: int = 9):
        """Depthwise Gaussian blur (B,C,H,W) on the current device/dtype."""
        if sigma <= 0:
            return imgs
        k = int(2 * math.ceil(3 * sigma) + 1)
        k = max(3, min(k, kmax))  # cap kernel so blur stays light
        coords = torch.arange(k, device=imgs.device, dtype=imgs.dtype) - (k - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
        g = g / g.sum()
        kernel2d = (g[:, None] * g[None, :])[None, None, :, :]  # (1,1,k,k)
        kernel2d = kernel2d.to(imgs.dtype)
        C = imgs.shape[1]
        weight = kernel2d.repeat(C, 1, 1, 1)  # (C,1,k,k)
        padding = k // 2
        return F.conv2d(imgs, weight, padding=padding, groups=C)

    @torch.no_grad()
    def _apply_low_pass_on_reals(real_imgs: torch.Tensor, epoch: int, args):
        if not getattr(args, 'low_pass', False):
            return real_imgs

        if epoch < args.low_pass_ch1:
            sigma = float(args.low_pass_sigma_lvl2)
            p_clean = float(args.low_pass_p_clean_pre)
        elif epoch < args.low_pass_ch2:
            sigma = float(args.low_pass_sigma_lvl1)
            p_clean = float(args.low_pass_p_clean_mid)
        else:
            return real_imgs

        if sigma <= 0.0:
            return real_imgs

        N = real_imgs.size(0)
        keep_clean = torch.rand(N, device=real_imgs.device) < p_clean
        if keep_clean.all():
            return real_imgs

        idx = (~keep_clean).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return real_imgs

        subset = real_imgs.index_select(0, idx)
        subset_blur = _gaussian_blur_2d(subset, sigma=sigma, kmax=9).clamp_(-1, 1)
        out = real_imgs.clone()
        out.index_copy_(0, idx, subset_blur)
        return out

    # Resume
    global_step, init_epoch = 0, 0
    if getattr(args, 'resume', False):
        ckpt_file = os.path.join(exp_path, 'content.pth')
        if os.path.exists(ckpt_file):
            ckpt = torch.load(ckpt_file, map_location=device)
            init_epoch = ckpt['epoch']
            netG.load_state_dict(ckpt['netG_dict'])
            optG.load_state_dict(ckpt['optimizerG'])
            schedulerG.load_state_dict(ckpt['schedulerG'])
            netD.load_state_dict(ckpt['netD_dict'])
            optD.load_state_dict(ckpt['optimizerD'])
            schedulerD.load_state_dict(ckpt['schedulerD'])
            global_step = ckpt['global_step']
            print(f"=> loaded checkpoint (epoch {ckpt['epoch']})")
        else:
            ckpt_file = os.path.join(exp_path, f"netG_{args.resume_checkpoint}.pth")
            if os.path.exists(ckpt_file):
                state_dict = torch.load(ckpt_file, map_location=device)
                netG.load_state_dict(state_dict)
                global_step, init_epoch = 1142, args.resume_checkpoint

    # Training knobs
    amp_enabled = False  # (device.type == 'cuda')
    g_grad_clip = float(getattr(args, 'g_grad_clip', 1.0))
    tanh_temp = float(getattr(args, 'tanh_temp', 1.0))
    lambda_wrong = float(getattr(args, "lambda_wrong_plane", 0.1))
    # Lazy R1 frequency (optional, set <=0 or omit arg to disable)
    lazy_reg_every = int(getattr(args, 'lazy_reg_every', 0))
    if lazy_reg_every <= 0:
        lazy_reg_every = None

    # Outer loop
    pbar_outer = range(init_epoch, args.num_epoch + 1)
    if getattr(args, 'verbose', True):
        pbar_outer = tqdm(pbar_outer, desc='Epochs', dynamic_ncols=True)

    for epoch in pbar_outer:
        iters_per_epoch = min(len(x_loader), len(y_loader), len(z_loader))
        inner = range(iters_per_epoch)
        if getattr(args, 'verbose', True):
            inner = tqdm(inner, desc=f"Epoch {epoch}", leave=False, dynamic_ncols=True)

        for _ in inner:
            # 1) Real batch (all planes) + preprocessing
            x_img = next(x_iter); y_img = next(y_iter); z_img = next(z_iter)
            real_imgs, plane_labels = _concat_and_shuffle(x_img, y_img, z_img, device)
            real_imgs = _apply_low_pass_on_reals(real_imgs, epoch, args)

            # timesteps: T-1 → 0
            t_indices = list(range(args.num_timesteps - 1, -1, -1))

            # stats for logging (on CPU scalars / detached)
            real_logit_sum = torch.zeros(args.num_timesteps, device=device)
            real_count = torch.zeros(args.num_timesteps, device=device)
            fake_logit_sum = torch.zeros(args.num_timesteps, device=device)
            fake_count = torch.zeros(args.num_timesteps, device=device)

            d_loss_total_sum = 0.0
            d_loss_real_sum = 0.0
            d_loss_wrong_sum = 0.0
            d_loss_fake_sum = 0.0
            d_loss_steps = 0

            g_loss_total_sum = 0.0
            g_loss_steps = 0

            # 2) Initialize one 3D noise trajectory per inner iteration
            x_3d = create_random_3d_noise(
                args.generated_images,
                args.num_channels,
                args.image_size, args.image_size, args.image_size,
                device
            )
            # Fixed z for the whole trajectory (can also resample per t if you want)
            latent_z = torch.randn(args.generated_images, args.nz, device=device)

            # 3) Walk timesteps from T-1 → 0, interleaving D and G
            for t_idx in t_indices:
                t_vec_fake = torch.full(
                    (args.generated_images,),
                    t_idx,
                    dtype=torch.int64,
                    device=device
                )

                # 3a) DISCRIMINATOR STEPS
                for _d in range(d_steps):
                    for p in netD.parameters():
                        p.requires_grad_(True)
                    optD.zero_grad(set_to_none=True)

                    autocast_ctx = autocast(
                        device_type='cuda',
                        dtype=torch.float16,
                        enabled=amp_enabled
                    ) if amp_enabled else nullcontext()

                    with autocast_ctx:
                        # ----- Real path at this timestep -----
                        # You can either fix t_real = t_idx or sample randomly;
                        # here we tie it to current t_idx for cleaner conditioning.
                        t_real = torch.full(
                            (real_imgs.size(0),),
                            t_idx,
                            dtype=torch.int64,
                            device=device
                        )
                        x_t_real, x_tp1_real = q_sample_pairs(coeff, real_imgs, t_real)
                        logits_real = netD(x_t_real, t_real, plane_labels, x_tp1_real)
                        logits_real = logits_real.view(-1)
                        if logit_clamp is not None:
                            logits_real = logits_real.clamp(
                                min=-float(logit_clamp),
                                max=float(logit_clamp)
                            )
                        if args.loss_function == "ns":
                            d_loss_real = F.softplus(-logits_real).mean()
                        elif args.loss_function == "hinge":
                            d_loss_real = F.relu(1.0 - logits_real).mean()
                        else:
                            raise ValueError(f"Unknown loss function: {args.loss_function}")

                        # ----- Wrong-plane REAL path (treated as FAKE) -----
                        # Create wrong labels: shift by 1 or 2 modulo 3
                        wrong_plane_labels = (plane_labels + torch.randint(
                            1, 3, plane_labels.shape, device=device
                        )) % 3

                        logits_wrong = netD(x_t_real, t_real, wrong_plane_labels, x_tp1_real)
                        logits_wrong = logits_wrong.view(-1)

                        if logit_clamp is not None:
                            logits_wrong = logits_wrong.clamp(
                                min=-float(logit_clamp),
                                max=float(logit_clamp)
                            )

                        if lambda_wrong > 0:
                            if args.loss_function == "ns":
                                d_loss_wrong = F.softplus(logits_wrong).mean()
                            elif args.loss_function == "hinge":
                                d_loss_wrong = F.relu(1.0 + logits_wrong).mean()
                            else:
                                raise ValueError(f"Unknown loss function: {args.loss_function}")        
                        else:
                            d_loss_wrong = torch.zeros((), device=device)

                        with torch.no_grad():
                            real_logit_sum[t_idx] += logits_real.mean()
                            real_count[t_idx] += 1

                        # ----- Fake path: use current x_3d as x_{t+1} -----
                        with torch.no_grad():
                            x0_pred_fake = netG(x_3d, t_vec_fake, latent_z, tanh_temp)
                            x_fake_t = sample_posterior(pos_coeff, x0_pred_fake, x_3d, t_vec_fake)

                        max_size = x_fake_t.shape[-1]
                        idx_mat = create_balanced_slice_indices(
                            args.generated_images,
                            slices_per_sample,
                            max_size,
                            device=x_fake_t.device,
                            strategy=slice_strategy
                        )

                        cur_x, lab_x = extract_plane_slices_controlled(x_fake_t, 'x', slice_indices_matrix=idx_mat)
                        prev_x, _    = extract_plane_slices_controlled(x_3d,     'x', slice_indices_matrix=idx_mat)
                        cur_y, lab_y = extract_plane_slices_controlled(x_fake_t, 'y', slice_indices_matrix=idx_mat)
                        prev_y, _    = extract_plane_slices_controlled(x_3d,     'y', slice_indices_matrix=idx_mat)
                        cur_z, lab_z = extract_plane_slices_controlled(x_fake_t, 'z', slice_indices_matrix=idx_mat)
                        prev_z, _    = extract_plane_slices_controlled(x_3d,     'z', slice_indices_matrix=idx_mat)

                        fake_curr = torch.cat([cur_x, cur_y, cur_z], dim=0)
                        fake_prev = torch.cat([prev_x, prev_y, prev_z], dim=0)
                        labs_fake = torch.cat([lab_x, lab_y, lab_z], dim=0)

                        perm = torch.randperm(fake_curr.size(0), device=device)
                        fake_curr = fake_curr[perm]
                        fake_prev = fake_prev[perm]
                        labs_fake = labs_fake[perm]

                        t_full_fake = torch.full(
                            (fake_curr.size(0),),
                            t_idx,
                            dtype=torch.int64,
                            device=device
                        )

                        logits_fake = netD(fake_curr.detach(), t_full_fake, labs_fake, fake_prev.detach())
                        logits_fake = logits_fake.view(-1)
                        if logit_clamp is not None:
                            logits_fake = logits_fake.clamp(
                                min=-float(logit_clamp),
                                max=float(logit_clamp)
                            )

                        if args.loss_function == "ns":
                            d_loss_fake = F.softplus(logits_fake).mean()
                        elif args.loss_function == "hinge":
                            d_loss_fake = F.relu(1.0 + logits_fake).mean()
                        else:
                            raise ValueError(f"Unknown loss function: {args.loss_function}")

                        with torch.no_grad():
                            fake_logit_sum[t_idx] += logits_fake.mean()
                            fake_count[t_idx] += 1

                        d_reg = torch.zeros((), device=device)
                        if lazy_reg_every is not None and (global_step % lazy_reg_every == 0):
                            # R1 on real x_t for this timestep
                            x_t_reg = x_t_real.detach().to(torch.float32).requires_grad_(True)
                            x_tp1_reg = x_tp1_real.detach().to(torch.float32)
                            D_real_reg = netD(x_t_reg, t_real, plane_labels, x_tp1_reg).sum()
                            grad = torch.autograd.grad(D_real_reg, x_t_reg, create_graph=True)[0]
                            d_reg = (grad.view(grad.size(0), -1).norm(2, dim=1) ** 2).mean() * \
                                    (float(getattr(args, 'r1_gamma', 0.5)) / 2.0)

                        d_total = (
                            d_loss_real
                            + d_loss_fake
                            + lambda_wrong * d_loss_wrong
                            + d_reg
                        )

                    scalerD.scale(d_total).backward()
                    scalerD.step(optD)
                    scalerD.update()

                    d_loss_total_sum += float(d_total.detach().item())
                    d_loss_real_sum += float(d_loss_real.detach().item())
                    d_loss_wrong_sum += float(d_loss_wrong.detach().item())
                    d_loss_fake_sum += float(d_loss_fake.detach().item())
                    d_loss_steps += 1

                # 3b) GENERATOR STEP @ t_idx
                for p in netD.parameters():
                    p.requires_grad_(False)
                optG.zero_grad(set_to_none=True)

                autocast_ctx = autocast(
                    device_type='cuda',
                    dtype=torch.float16,
                    enabled=amp_enabled
                ) if amp_enabled else nullcontext()

                with autocast_ctx:
                    # Use current x_3d (x_{t+1}) to produce x_t
                    x0_pred = netG(x_3d, t_vec_fake, latent_z, tanh_temp)
                    x_fake_t = sample_posterior(pos_coeff, x0_pred, x_3d, t_vec_fake)

                    max_size = x_fake_t.shape[-1]
                    idx_mat = create_balanced_slice_indices(
                        args.generated_images,
                        slices_per_sample,
                        max_size,
                        device=x_fake_t.device,
                        strategy=slice_strategy
                    )

                    cur_x, lab_x = extract_plane_slices_controlled(x_fake_t, 'x', slice_indices_matrix=idx_mat)
                    prev_x, _    = extract_plane_slices_controlled(x_3d,     'x', slice_indices_matrix=idx_mat)
                    cur_y, lab_y = extract_plane_slices_controlled(x_fake_t, 'y', slice_indices_matrix=idx_mat)
                    prev_y, _    = extract_plane_slices_controlled(x_3d,     'y', slice_indices_matrix=idx_mat)
                    cur_z, lab_z = extract_plane_slices_controlled(x_fake_t, 'z', slice_indices_matrix=idx_mat)
                    prev_z, _    = extract_plane_slices_controlled(x_3d,     'z', slice_indices_matrix=idx_mat)

                    fake_curr = torch.cat([cur_x, cur_y, cur_z], dim=0)
                    fake_prev = torch.cat([prev_x, prev_y, prev_z], dim=0)
                    labs_fake = torch.cat([lab_x, lab_y, lab_z], dim=0)

                    perm = torch.randperm(fake_curr.size(0), device=device)
                    fake_curr = fake_curr[perm]
                    fake_prev = fake_prev[perm]
                    labs_fake = labs_fake[perm]

                    t_full_fake = torch.full(
                        (fake_curr.size(0),),
                        t_idx,
                        dtype=torch.int64,
                        device=device
                    )

                    logits_g = netD(fake_curr, t_full_fake, labs_fake, fake_prev.detach())
                    logits_g = logits_g.view(-1)
                    if logit_clamp is not None:
                        logits_g = logits_g.clamp(
                            min=-float(logit_clamp),
                            max=float(logit_clamp)
                        )

                    if args.loss_function == "ns":
                        g_loss = F.softplus(-logits_g).mean()
                    elif args.loss_function == "hinge":
                        g_loss = -logits_g.mean()
                    else:
                        raise ValueError(f"Unknown loss function: {args.loss_function}")

                scalerG.scale(g_loss).backward()
                scalerG.unscale_(optG)
                if g_grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=g_grad_clip)
                scalerG.step(optG)
                scalerG.update()

                g_loss_total_sum += float(g_loss.detach().item())
                g_loss_steps += 1

                # --------------------------
                # 3c) Advance diffusion chain
                # --------------------------
                x_3d = x_fake_t.detach()

            # =============================
            # 4) Iteration-level logging
            # =============================
            global_step += 1

            # D logits per timestep
            for t_val in range(args.num_timesteps):
                if real_count[t_val] > 0:
                    mean_real = (real_logit_sum[t_val] / real_count[t_val]).item()
                    experiment.log_metric(f"iter/D_real_logit_mean_t{t_val}", float(mean_real), step=global_step)
                if fake_count[t_val] > 0:
                    mean_fake = (fake_logit_sum[t_val] / fake_count[t_val]).item()
                    experiment.log_metric(f"iter/D_fake_logit_mean_t{t_val}", float(mean_fake), step=global_step)

            d_total_mean = d_loss_total_sum / max(1, d_loss_steps)
            d_real_mean = d_loss_real_sum / max(1, d_loss_steps)
            d_wrong_mean = d_loss_wrong_sum / max(1, d_loss_steps)
            d_fake_mean = d_loss_fake_sum / max(1, d_loss_steps)
            g_total_mean = g_loss_total_sum / max(1, g_loss_steps)

            metrics = {
                'loss/D_total': d_total_mean,
                'loss/D_real': d_real_mean,
                'loss/D_wrong': d_wrong_mean,
                'loss/D_fake': d_fake_mean,
                'loss/G_total': g_total_mean,
            }
            log_comet_metrics(experiment, metrics, global_step)
            log_comet_gradients(experiment, {"netG": netG, "netD": netD}, global_step)

            if getattr(args, 'verbose', True) and isinstance(inner, tqdm):
                inner.set_postfix({
                    'D': f"{d_total_mean:.3f}",
                    'G': f"{g_total_mean:.3f}"
                })

        # Epoch end
        if not getattr(args, 'no_lr_decay', False):
            schedulerG.step(); schedulerD.step()

        # Qualitative & structural eval
        with torch.no_grad():
            eval_G = netG
            eval_G.eval()
            Bv = max(1, getattr(args, 'eval_n_vols', 2))
            x0 = create_random_3d_noise(
                Bv, args.num_channels,
                args.image_size, args.image_size, args.image_size,
                device
            )
            x = x0
            for i in reversed(range(args.num_timesteps)):
                t = torch.full((Bv,), i, dtype=torch.int64, device=device)
                latent = torch.randn(Bv, args.nz, device=device)
                x0_pred = eval_G(x, t, latent, tanh_temp)
                x = sample_posterior(pos_coeff, x0_pred, x, t).detach()
            gen_vols = x
            log_comet_grid_samples(args, experiment, device, exp_path, eval_G, pos_coeff, epoch)
            log_preview_real_images(
                experiment,
                x_loader,
                y_loader,
                z_loader,
                exp_path, epoch,
                _apply_low_pass_on_reals, args
            )
            log_intensity_stats_and_plot(experiment, next(x_iter), gen_vols, exp_path, epoch)
            log_forward_vs_reverse_trajectory(
                args=args,
                experiment=experiment,
                device=device,
                exp_path=exp_path,
                netG=netG,
                coeff=coeff,
                pos_coeff=pos_coeff,
                real_loader=x_loader,
                epoch=epoch,
                axis=0
            )
            structural_descriptors_compare(
                next(x_iter), gen_vols,
                experiment=experiment,
                exp_path=exp_path,
                epoch=epoch,
                max_slices_per_volume=args.batch_size
            )

            def _gather_real_por(loader, take_batches=1):
                vals = []; it = iter(loader)
                for _ in range(take_batches):
                    try:
                        imgs = next(it).to(device)
                    except StopIteration:
                        break
                    vals.append(_porosity_2d(imgs))
                return torch.cat(vals, dim=0) if vals else torch.empty(0, device=device)

            por_real = torch.cat(
                [_gather_real_por(y_loader),
                 _gather_real_por(y_loader),
                 _gather_real_por(z_loader)], dim=0
            )
            if por_real.numel():
                experiment.log_metric("porosity_real_mean", float(por_real.mean().item()), step=epoch)
                experiment.log_metric("porosity_real_std", float(por_real.std(unbiased=False).item()), step=epoch)
            por_gen = _porosity_3d(gen_vols)
            experiment.log_metric("porosity_gen_mean", float(por_gen.mean().item()), step=epoch)
            experiment.log_metric("porosity_gen_std", float(por_gen.std(unbiased=False).item()), step=epoch)

        if epoch % args.save_ckpt_every == 0:
            ckpt = {
                'epoch': epoch + 1,
                'netG_dict': netG.state_dict(),
                'optimizerG': optG.state_dict(),
                'schedulerG': schedulerG.state_dict(),
                'netD_dict': netD.state_dict(),
                'optimizerD': optD.state_dict(),
                'schedulerD': schedulerD.state_dict(),
                'global_step': global_step,
                'two_phase_threshold': two_phase_threshold,
            }
            torch.save(ckpt, os.path.join(exp_path, 'content.pth'))
            torch.save(netG.state_dict(), os.path.join(exp_path, f'netG_{epoch}.pth'))
            experiment.log_model(f"netG_epoch_{epoch}", os.path.join(exp_path, f'netG_{epoch}.pth'))
            print(f"Checkpoint saved at epoch {epoch}")


if __name__ == '__main__':
    import argparse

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

        # ──────────────────────────────
        # Run / Logging
        # ──────────────────────────────
        g = p.add_argument_group('Run / Logging')
        g.add_argument('--exp', type=str, default='mp_illite_new', help='Experiment name; used in comet logging/checkpoints.')
        g.add_argument('--seed', type=int, default=1024, help='Random seed.')
        add_bool_arg(g, 'deterministic', False, 'Enable deterministic/cuDNN-safe ops (slower).')
        add_bool_arg(g, 'resume', True, 'Resume from latest checkpoint in the experiment directory.')
        g.add_argument('--resume_checkpoint', type=int, default=6, help='Resume from latest checkpoint in the experiment directory.')
        add_bool_arg(g, 'verbose', True, 'Verbose logging to console.')

        # ──────────────────────────────
        # Dataset & Normalization
        # ──────────────────────────────
        g = p.add_argument_group('Dataset & Normalization')
        g.add_argument('--dataset', type=str, default='2d3d_gen', help='Dataset id/folder label; affects saved checkpoints & misc.')
        g.add_argument('--image_size', type=int, default=64, help='Square crop size (pixels).')
        g.add_argument('--num_channels', type=int, default=1, help='Image channels (1=grayscale).')
        add_bool_arg(g, 'centered', True, 'Scale inputs to [-1, 1]. If off, assumes [0, 1].')
        g.add_argument('--data_paths', type=dict, default={
            'x': [
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_yz_00_x0.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_yz_01_x62.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_yz_02_x124.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_yz_03_x186.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_yz_04_x249.tif.tif',
            ],
            'y': [
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xz_00_y0.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xz_01_y62.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xz_02_y124.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xz_03_y186.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xz_04_y249.tif.tif',
            ],
            'z': [
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xy_00_z0.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xy_01_z62.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xy_02_z124.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xy_03_z186.tif.tif',
                '/export/home/aaouf/workspace/images/savonnieres_carbonate/resized_slice_xy_04_z249.tif.tif',
            ],
        }, help='Dict axis->list of TIFF paths.')
        g.add_argument('--crops_per_image', type=int, default=1500, help='Random crops per source image per epoch (per axis).')
        # 3D→2D Slicing (what D sees)
        g = p.add_argument_group('3D→2D Slicing (Discriminator view)')
        g.add_argument('--num_slices_per_direction', type=int, default=16, help='# slices drawn along each axis per volume.')
        g.add_argument('--slice_sampling_strategy', type=str, default='stratified', choices=['random', 'uniform', 'stratified'], help='How slice indices are chosen within a volume.')

        # ──────────────────────────────
        # Latent & Temporal Conditioning
        # ──────────────────────────────
        g = p.add_argument_group('Latent & Temporal Conditioning')
        g.add_argument('--nz', type=int, default=100, help='Latent z dimensionality for the diffusion process.')
        g.add_argument('--t_emb_dim', type=int, default=256, help='Time-embedding dimension (used in G and D blocks).')
        add_bool_arg(g, 'conditional', True, 'Generator enables noise/time conditioning.')
        g.add_argument('--z_emb_dim', type=int, default=128, help='Generator dimensionality of z embedding for conditioning.')

        # ──────────────────────────────
        # Generator Architecture (only G)
        # ──────────────────────────────
        g = p.add_argument_group('Generator Architecture')
        g.add_argument('--num_channels_dae', type=int, default=16, help='G: initial channels in denoising backbone.')
        g.add_argument('--ch_mult', nargs='+', type=int, default=[1, 2, 2, 4], help='G per-stage channel multipliers.')
        g.add_argument('--num_res_blocks', type=int, default=3, help='G ResNet blocks per resolution stage.')
        g.add_argument('--attn_resolutions', nargs='+', type=int, default=[16], help='G resolutions (px) with self-attention.')
        g.add_argument('--n_mlp', type=int, default=3, help='number of mlp layers for z')
        g.add_argument('--dropout', type=float, default=0.0, help='G dropout in ResNet blocks.')
        add_bool_arg(g, 'resamp_with_conv', True, 'G uses conv-based up/downsampling.')
        add_bool_arg(g, 'fir', False, 'G uses FIR up/downsampling kernels.')
        g.add_argument('--fir_kernel', nargs='+', type=int, default=[1, 3, 3, 1], help='FIR kernel coefficients (if --fir).')
        add_bool_arg(g, 'skip_rescale', True, 'G skip-rescale trick for residual blocks.')
        g.add_argument('--resblock_type', type=str, default='biggan', choices=['biggan', 'ddpm'], help='G residual block style.')
        g.add_argument('--progressive', type=str, default='none', choices=['none', 'output_skip', 'residual'], help='G progressive output type.')
        g.add_argument('--progressive_input', type=str, default='residual', choices=['none', 'input_skip', 'residual'], help='G progressive input type.')
        g.add_argument('--progressive_combine', type=str, default='sum', choices=['sum', 'cat'], help='G: how to combine progressive paths.')
        add_bool_arg(g, 'use_checkpoint', True, 'G uses gradient checkpointing to save memory.')

        # ──────────────────────────────
        # Generator Output Schedule (tanh temperature)
        # ──────────────────────────────
        g = p.add_argument_group('Generator Output Schedule')
        add_bool_arg(g, 'not_use_tanh', False, 'G removes final tanh (linear output); clamp only when saving.')
        g.add_argument('--tanh_temp', type=float, default=1.0, help='Fixed temperature multiplier for tanh on G logits.')

        # ──────────────────────────────
        # Discriminator Controls
        # (D channels are defined inside the D class; no width flag here)
        # ──────────────────────────────
        g = p.add_argument_group('Discriminator Controls')
        g.add_argument('--ngf', type=int, default=64, help='[D ONLY] Base channel multiplier for discriminator.')
        add_bool_arg(g, 'use_sn_D', True, 'Apply Spectral Normalization to all Conv/Linear in D.')

        # ──────────────────────────────
        # Diffusion Schedule (noise)
        # ──────────────────────────────
        g = p.add_argument_group('Diffusion Schedule')
        g.add_argument('--num_timesteps', type=int, default=2, help='Number of diffusion steps (T).')
        g.add_argument('--schedule', type=str, default='cosine', choices=['vp', 'geometric', 'cosine'], help='Diffusion noise schedule.')
        g.add_argument('--beta_min', type=float, default=0.1, help='Diffusion β_min (VP/geometric).')
        g.add_argument('--beta_max', type=float, default=20.0, help='Diffusion β_max (VP/geometric).')

        # ──────────────────────────────
        # Optimization & Training Loop
        # ──────────────────────────────
        g = p.add_argument_group('Optimization & Loop')
        g.add_argument('--loss_function', type=str, default='ns', choices=['ns', 'hinge'],help='GAN loss: non-saturating (ns) or hinge.')
        g.add_argument('--lr_g', type=float, default=2e-4, help='Generator learning rate.')
        g.add_argument('--lr_d', type=float, default=1e-5, help='Discriminator learning rate (TTUR).')
        add_bool_arg(g, 'no_lr_decay', False, 'Disable LR decay / schedulers.')
        g.add_argument('--warmup_steps', type=int, default=200, help='Linear LR warmup steps at start of training.')
        g.add_argument('--beta1', type=float, default=0.0, help='Adam β1.')
        g.add_argument('--beta2', type=float, default=0.9, help='Adam β2.')
        g.add_argument('--num_epoch', type=int, default=1200, help='Max training epochs.')
        g.add_argument('--batch_size', type=int, default=16, help='Nominal batch size (slice loader may override).')
        g.add_argument('--generated_images', type=int, default=2, help='# volumes generated per training iteration.')
        g.add_argument('--d_steps', type=int, default=1, help='Discriminator updates per iteration.')
        g.add_argument('--lambda_wrong_plane', type=float, default=0.0, help='Weight for wrong-plane real-as-fake loss in the discriminator.')

        # ──────────────────────────────
        # Regularization & Stability
        # ──────────────────────────────
        g = p.add_argument_group('Regularization & Stability')
        g.add_argument('--r1_gamma', type=float, default=1, help='R1 penalty strength on real images (zero-centered grad penalty) to D.')
        g.add_argument('--g_grad_clip', type=float, default=12, help='Gradient norm clip for G (0 or <0 to disable).')
        g.add_argument('--logit_clamp', type=float, default=10, help='Safety clamp for D logits (diagnostic; avoid relying on it).')

        # ──────────────────────────────
        # Augmentation: Low-pass Curriculum
        # ──────────────────────────────
        g = p.add_argument_group('Augmentation')
        add_bool_arg(g, 'low_pass', False, 'Enable light Gaussian low-pass on REAL images only.')
        g.add_argument('--low_pass_ch1', type=int, default=2, help='Epoch checkpoint 1 (end of level-2 blur).')
        g.add_argument('--low_pass_ch2', type=int, default=6, help='Epoch checkpoint 2 (end of level-1 blur).')
        g.add_argument('--low_pass_sigma_lvl2', type=float, default=0.6, help='Sigma for level-2 (earliest stage) blur; keep mild (<=1.0).')
        g.add_argument('--low_pass_sigma_lvl1', type=float, default=0.5, help='Sigma for level-1 (middle stage) blur; very light (<=0.6).')
        g.add_argument('--low_pass_p_clean_pre', type=float, default=0.3, help='P(keep REAL image clean) before ch1.')
        g.add_argument('--low_pass_p_clean_mid', type=float, default=0.6, help='P(keep REAL image clean) between ch1 and ch2.')

        # ──────────────────────────────
        # Evaluation & Checkpoints
        # ──────────────────────────────
        g = p.add_argument_group('Evaluation & Checkpoints')
        g.add_argument('--eval_n_vols', type=int, default=2, help='Volumes to generate for eval/plots.')
        g.add_argument('--save_ckpt_every', type=int, default=2, help='Checkpoint save interval (epochs).')

        # ──────────────────────────────
        # Optional Postprocess
        # ──────────────────────────────
        g = p.add_argument_group('Optional Postprocess')
        g.add_argument('--two_phase_threshold', type=float, default=-0.2, help='If set, apply 2-phase threshold at this value for logging only.')

        return p

    args = build_argparser().parse_args()
    train(args)
