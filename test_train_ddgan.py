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


def sample_from_model_3d(coeff: PosteriorCoefficients, generator: nn.Module, n_time: int, x_init: torch.Tensor, nz: int, t_stride: int = 1, reuse_z: bool = True, amp_enabled: bool = True) -> torch.Tensor:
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
            x0 = generator(x, t, z)
            x = sample_posterior(coeff, x0, x, t)
    return x.detach()


def get_models(args, device: torch.device):
    import torch.optim as optim

    netG = NCSNpp(args).to(device)
    act = nn.LeakyReLU(0.2)
    if args.image_size < 63:
        netD = Discriminator_small(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=act, use_sn_D=args.use_sn_D, predict_plane=args.predict_plane)
    elif args.image_size < 129:
        netD = Discriminator_medium(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=act, use_sn_D=args.use_sn_D, predict_plane=args.predict_plane)
    else:
        netD = Discriminator_large(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=act, use_sn_D=args.use_sn_D, predict_plane=args.predict_plane)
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


def log_comet_hist_gradients(experiment, models: dict, step: int):
    for model_name, model in models.items():
        g_l2, _ = get_model_grad_stats(model)
        experiment.log_metric(f"{model_name}_grad_l2_step", g_l2, step=step)
        for name, layer in zip(model._modules, model.children()):
            if "activ" in name or "pool" in name or "norm" in name or not hasattr(layer, "weight") or layer.weight.grad is None:
                continue
            wname = "%s:%s/%s.%s" % (model_name, "gradient", name, "weight")
            bname = "%s:%s/%s.%s" % (model_name, "gradient", name, "bias")
            experiment.log_histogram_3d(to_numpy(layer.weight.grad), name=wname, step=step)
            experiment.log_histogram_3d(to_numpy(layer.bias.grad), name=bname, step=step)


def log_comet_hist_weights(experiment, models: dict, step: int):
    for model_name, model in models.items():
        for name, layer in zip(model._modules, model.children()):
            if "activ" in name or "pool" in name or "norm" in name or not hasattr(layer, "weight") or layer.weight.grad is None:
                continue
            wname = "%s.%s.%s" % (model_name, name, "weight")
            bname = "%s.%s.%s" % (model_name, name, "bias")
            experiment.log_histogram_3d(to_numpy(layer.weight), name=wname, step=step)
            experiment.log_histogram_3d(to_numpy(layer.bias), name=bname, step=step)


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
            experiment.log_image(path, name=f"real_preview_epoch_{epoch}")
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
            t_stride=1, reuse_z=True, amp_enabled=True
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
                    experiment.log_image(path, name=f"{axis_name}_sample_{i}_epoch_{epoch}")
                except Exception:
                    pass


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

    # Paths
    parent_dir = f"./saved_info/dd_gan/{args.dataset}"
    exp_path = os.path.join(parent_dir, args.exp)
    os.makedirs(exp_path, exist_ok=True)

    # Datasets & loaders (batch per plane chosen to match fake slices per t)
    slices_per_sample = max(1, getattr(args, 'num_slices_per_direction', 8))
    slice_strategy = getattr(args, 'slice_sampling_strategy', 'stratified')
    t_stride = max(1, getattr(args, 't_subsample', 1))
    d_steps = max(1, getattr(args, 'd_steps', 1))
    logit_clamp = getattr(args, 'logit_clamp', None)
    g_unroll_k = int(getattr(args, 'g_unroll_k', 0))

    real_batch_size_per_plane = int(getattr(args, 'generated_images', 2)) * slices_per_sample

    x_dataset = SliceDataset(args.data_paths['x'], crop_size=args.image_size, crops_per_image=args.crops_per_image)
    y_dataset = SliceDataset(args.data_paths['y'], crop_size=args.image_size, crops_per_image=args.crops_per_image)
    z_dataset = SliceDataset(args.data_paths['z'], crop_size=args.image_size, crops_per_image=args.crops_per_image)

    def make_loader(ds):
        return DataLoader(
            ds,
            batch_size=real_batch_size_per_plane,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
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
    watch(netG)
    watch(netD)
    coeff = DiffusionCoefficients(args, device)
    pos_coeff = PosteriorCoefficients(args, device)

    # EMA (optional)
    use_ema = bool(getattr(args, 'use_ema', False))
    ema_decay = float(getattr(args, 'ema_decay', 0.9999))
    if use_ema:
        import copy
        netG_ema = copy.deepcopy(netG).eval()
        for p in netG_ema.parameters():
            p.requires_grad_(False)
        @torch.no_grad()
        def ema_update():
            for p_ema, p in zip(netG_ema.parameters(), netG.parameters()):
                p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
    else:
        netG_ema = None
        def ema_update():
            return None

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
        # return (x == 0).to(torch.float32)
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

    def _maybe_aug_pair(a, b):
        if not getattr(args, 'use_diffaug', False):
            return a, b
        if torch.rand(()) < 0.5: a = torch.flip(a, dims=[-1]); b = torch.flip(b, dims=[-1])
        if torch.rand(()) < 0.5: a = torch.flip(a, dims=[-2]); b = torch.flip(b, dims=[-2])
        if torch.rand(()) < 0.25: a = a.transpose(-1, -2).contiguous(); b = b.transpose(-1, -2).contiguous()
        return a, b

    def _microbatch_loop(curr, prev, labs, t_vec, mb, forward_fn):
        N = curr.size(0); outs = []; plane_preds = []
        for i in range(0, N, mb):
            j = min(i + mb, N)
            logits, plane_pred = forward_fn(curr[i:j], prev[i:j], labs[i:j], t_vec[i:j])
            if logit_clamp is not None:
                logits = logits.clamp(min=-float(logit_clamp), max=float(logit_clamp))
            outs.append(logits)
            plane_preds.append(plane_pred)
        return torch.cat(outs, dim=0), torch.cat(plane_preds, dim=0)

    @torch.no_grad()
    def _gaussian_blur_2d(imgs: torch.Tensor, sigma: float, kmax: int = 9):
        """Depthwise Gaussian blur (B,C,H,W) on the current device/dtype."""
        if sigma <= 0:
            return imgs
        k = int(2 * math.ceil(3 * sigma) + 1)
        k = max(5, min(k, kmax))  # cap kernel so blur stays light
        # 1D kernel
        coords = torch.arange(k, device=imgs.device, dtype=imgs.dtype) - (k - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
        g = g / g.sum()
        # 2D separable kernel
        kernel2d = (g[:, None] * g[None, :])[None, None, :, :]  # (1,1,k,k)
        kernel2d = kernel2d.to(imgs.dtype)
        C = imgs.shape[1]
        weight = kernel2d.repeat(C, 1, 1, 1)  # (C,1,k,k)
        padding = k // 2
        return F.conv2d(imgs, weight, padding=padding, groups=C)

    @torch.no_grad()
    def _apply_low_pass_on_reals(real_imgs: torch.Tensor, epoch: int, args):
        """
        Two checkpoints:
        [0, ch1):  level-2 blur (sigma_lvl2) with clean prob p_clean_pre
        [ch1, ch2): level-1 blur (sigma_lvl1) with clean prob p_clean_mid
        [ch2, ...): no blur
        Operates per-image with Bernoulli(p_clean_*).
        """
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
        # which images stay clean (no blur)
        keep_clean = torch.rand(N, device=real_imgs.device) < p_clean
        if keep_clean.all():
            return real_imgs

        idx = (~keep_clean).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return real_imgs

        # blur only the selected subset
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
            if bool(getattr(args, 'use_ema', False)) and 'netG_ema_dict' in ckpt:
                netG_ema.load_state_dict(ckpt['netG_ema_dict'])
            print(f"=> loaded checkpoint (epoch {ckpt['epoch']})")
        else:
            ckpt_file = os.path.join(exp_path, f"netG_{args.resume_checkpoint}.pth")
            if os.path.exists(ckpt_file):
                state_dict = torch.load(ckpt_file, map_location=device)
                netG.load_state_dict(state_dict)
                global_step, init_epoch = 1142, args.resume_checkpoint

    # Training knobs
    amp_enabled = False #(device.type == 'cuda')
    r1_gamma = float(getattr(args, 'r1_gamma', 0.5))
    lazy_reg = getattr(args, 'lazy_reg', None)
    g_grad_clip = float(getattr(args, 'g_grad_clip', 1.0))
    mb_slices = int(getattr(args, 'slices_microbatch', 2048))

    # Outer loop
    pbar_outer = range(init_epoch, args.num_epoch + 1)
    if getattr(args, 'verbose', True):
        pbar_outer = tqdm(pbar_outer, desc='Epochs', dynamic_ncols=True)

    for epoch in pbar_outer:
        # calculate the temp of tanh for this epoch start at args.tanh_temp_start and it should be 1 for epochs >= args.tanh_temp_inc_till
        if epoch >= getattr(args, 'tanh_temp_inc_till', 0):
            tanh_temp = 1.0
        else:
            temp_start = getattr(args, 'tanh_temp_start', 5.0)
            temp_inc = (1.0 - temp_start) / max(1, (getattr(args, 'tanh_temp_inc_till', 1) - 1))
            tanh_temp = temp_start + epoch * temp_inc
        # calculate the weight for the aux classification loss for this epoch
        if epoch >= getattr(args, 'loss_auxiliary_inc_till', 0):
            aux_classif_weight = getattr(args, 'loss_auxiliary_weight_end', 0.0)
        else:
            w_start = getattr(args, 'loss_auxiliary_weight_start', 0.0)
            w_inc = (getattr(args, 'loss_auxiliary_weight_end', 0.1) - w_start) / max(1, (getattr(args, 'loss_auxiliary_inc_till', 1) - 1))
            aux_classif_weight = w_start + epoch * w_inc
        iters_per_epoch = min(len(x_loader), len(y_loader), len(z_loader))
        inner = range(iters_per_epoch)
        if getattr(args, 'verbose', True):
            inner = tqdm(inner, desc=f"Epoch {epoch}", leave=False, dynamic_ncols=True)

        for _ in inner:
            x_img = next(x_iter); y_img = next(y_iter); z_img = next(z_iter)
            real_imgs, plane_labels = _concat_and_shuffle(x_img, y_img, z_img, device)
            real_score = torch.ones(real_imgs.size(0), device=device)
            
            # replace the plan value of 15% of the dataset and flip their real score to 0 to make the discriminator sensitive to plane information
            idx_flip = torch.randperm(real_imgs.size(0), device=device)[:int(0.15 * real_imgs.size(0))]
            plane_labels[idx_flip] = torch.randint(0, 3, (idx_flip.size(0),), device=device, dtype=torch.long)
            real_score[idx_flip] = 0.0
            
            plane_labels_encoded = F.one_hot(plane_labels, num_classes=3).to(torch.float32)
            real_imgs = _apply_low_pass_on_reals(real_imgs, epoch, args)

            t_indices = list(range(args.num_timesteps - 1, -1, -t_stride))

            real_logit_sum = torch.zeros(args.num_timesteps, device=device)
            real_count = torch.zeros(args.num_timesteps, device=device)
            fake_logit_sum = torch.zeros(args.num_timesteps, device=device)
            fake_count = torch.zeros(args.num_timesteps, device=device)

            # D updates
            for _d in range(d_steps):
                for p in netD.parameters(): p.requires_grad_(True)
                optD.zero_grad(set_to_none=True)

                autocast_ctx = autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled) if amp_enabled else nullcontext()

                # Real: same # sub-iters as fake, random t each
                d_loss_real_accum = 0.0
                d_loss_real_aux_accum = 0.0
                x_t_for_r1 = x_tp1_for_r1 = t_for_r1 = labs_for_r1 = None
                with autocast_ctx:
                    t_real = torch.randint(0, args.num_timesteps, (real_imgs.size(0),), device=device, dtype=torch.int64)
                    x_t, x_tp1 = q_sample_pairs(coeff, real_imgs, t_real)
                    
                    # replace the timestep value of 15% of the dataset and flip their real score to 0 to make the discriminator sensitive to timestep information
                    idx_t_flip = torch.randperm(real_imgs.size(0), device=device)[:int(0.15 * real_imgs.size(0))]
                    t_real[idx_t_flip] = torch.randint(0, args.num_timesteps, (idx_t_flip.size(0),), device=device, dtype=torch.int64)
                    real_score[idx_t_flip] = 0.0
                    
                    x_t.requires_grad_(True)
                    def fwd(curr_mb, prev_mb, labs_mb, t_mb):
                        return netD(curr_mb, t_mb, labs_mb, prev_mb) if args.predict_plane else netD(curr_mb, t_mb, labs_mb, prev_mb)
                    logits, plane_preds = _microbatch_loop(x_t, x_tp1, plane_labels, t_real, mb_slices, fwd)
                    logits = logits.view(-1)
                    if args.loss_function == "ns":
                        # Use binary cross-entropy with logits. This is a general form of the non-saturating
                        # loss that directly uses the `real_score` as the target labels for the logits.
                        d_loss_real = F.binary_cross_entropy_with_logits(logits, real_score)
                    elif args.loss_function == "hinge":
                        # Convert real_score from {1, 0} to target labels {+1, -1}.
                        target = 2 * real_score - 1
                        # Apply the hinge loss formula: max(0, 1 - target * logit).
                        # This pushes logits towards >= 1 for real pairs and <= -1 for flipped-plane pairs.
                        d_loss_real = F.relu(1.0 - target * logits).mean()
                    elif args.loss_function == "wgan":
                        # For WGAN, we want to maximize logits for real pairs and minimize for fake/flipped pairs.
                        # Convert real_score from {1, 0} to target labels {+1, -1}.
                        target = 2 * real_score - 1
                        # The loss is -target * logit.
                        # If target is 1 (real), loss is -logit (pushing logit up).
                        # If target is -1 (flipped), loss is +logit (pushing logit down).
                        d_loss_real = (-target * logits).mean()
                    else:
                        raise ValueError(f"Unknown loss function: {args.loss_function}")
                    # Auxiliary classification loss
                    d_loss_real_aux_accum = d_loss_real_aux_accum + F.cross_entropy(plane_labels_encoded, plane_labels, reduction='mean')
                    d_loss_real_accum = d_loss_real_accum + d_loss_real
                    with torch.no_grad():
                        for t_val in torch.unique(t_real):
                            mask = (t_real == t_val); real_logit_sum[t_val] += logits[mask].mean(); real_count[t_val] += 1
                    if x_t_for_r1 is None:
                        x_t_for_r1 = x_t.detach(); x_tp1_for_r1 = x_tp1.detach(); t_for_r1 = t_real.detach(); labs_for_r1 = plane_labels.detach()
                # Fake: sweep t and score
                with autocast_ctx:
                    x_3d_prev = create_random_3d_noise(args.generated_images, args.num_channels, args.image_size, args.image_size, args.image_size, device)
                    d_loss_fake_accum = 0.0
                    d_loss_fake_aux_accum = 0.0
                    latent_z = torch.randn(args.generated_images, args.nz, device=device)
                    for t_idx in t_indices:
                        t_vec = torch.full((args.generated_images,), t_idx, dtype=torch.int64, device=device)
                        with torch.no_grad():
                            x0_pred = netG(x_3d_prev, t_vec, latent_z, tanh_temp)
                            x_3d = sample_posterior(pos_coeff, x0_pred, x_3d_prev, t_vec)
                        max_size = x_3d.shape[-1]
                        idx_mat = create_balanced_slice_indices(args.generated_images, slices_per_sample, max_size, device=x_3d.device, strategy=slice_strategy)
                        cur_x, lab_x = extract_plane_slices_controlled(x_3d, 'x', slice_indices_matrix=idx_mat)
                        prev_x, _    = extract_plane_slices_controlled(x_3d_prev, 'x', slice_indices_matrix=idx_mat)
                        cur_y, lab_y = extract_plane_slices_controlled(x_3d, 'y', slice_indices_matrix=idx_mat)
                        prev_y, _    = extract_plane_slices_controlled(x_3d_prev, 'y', slice_indices_matrix=idx_mat)
                        cur_z, lab_z = extract_plane_slices_controlled(x_3d, 'z', slice_indices_matrix=idx_mat)
                        prev_z, _    = extract_plane_slices_controlled(x_3d_prev, 'z', slice_indices_matrix=idx_mat)
                        cur_x, prev_x = _maybe_aug_pair(cur_x, prev_x)
                        cur_y, prev_y = _maybe_aug_pair(cur_y, prev_y)
                        cur_z, prev_z = _maybe_aug_pair(cur_z, prev_z)
                        fake_curr = torch.cat([cur_x, cur_y, cur_z], dim=0)
                        fake_prev = torch.cat([prev_x, prev_y, prev_z], dim=0)
                        labs = torch.cat([lab_x, lab_y, lab_z], dim=0)
                        fake_score = torch.ones(fake_curr.size(0), device=device)
                        #  replace the plan value of 15% of the dataset and flip their real score to 0 to make the discriminator sensitive to plane information
                        idx_flip = torch.randperm(cur_x.size(0), device=device)[:int(0.15 * cur_x.size(0))]
                        labs[idx_flip] = torch.randint(0, 3, (idx_flip.size(0),), device=device, dtype=torch.long)
                        fake_score[idx_flip] = 0.0
                        labs_encoded = F.one_hot(labs, num_classes=3).to(torch.float32)
                        perm = torch.randperm(fake_curr.size(0), device=device)
                        fake_curr = fake_curr[perm]; fake_prev = fake_prev[perm]; labs = labs[perm]; labs_encoded = labs_encoded[perm]
                        t_full = torch.full((fake_curr.size(0),), t_idx, dtype=torch.int64, device=device)
                        # replace the timestep value of 15% of the dataset and flip their real score to 0 to make the discriminator sensitive to timestep information
                        idx_t_flip = torch.randperm(cur_x.size(0), device=device)[:int(0.15 * cur_x.size(0))]
                        t_full[idx_t_flip] = torch.randint(0, args.num_timesteps, (idx_t_flip.size(0),), device=device, dtype=torch.int64)
                        fake_score[idx_t_flip] = 0.0
                        def fwd(curr_mb, prev_mb, labs_mb, t_mb):
                            return netD(curr_mb, t_mb, labs_mb, prev_mb)
                        logits, plane_preds = _microbatch_loop(fake_curr.detach(), fake_prev.detach(), labs, t_full, mb_slices, fwd)
                        logits = logits.view(-1)
                        if args.loss_function == "ns":
                            d_loss_fake = F.binary_cross_entropy_with_logits(logits, 1.0 - fake_score)
                        elif args.loss_function == "hinge":
                            target = 1.0 - 2.0 * fake_score
                            d_loss_fake = F.relu(1.0 - target * logits).mean()
                        elif args.loss_function == "wgan":
                            target = 1.0 - 2.0 * fake_score
                            d_loss_fake = (-target * logits).mean()
                        else:
                            raise ValueError(f"Unknown loss function: {args.loss_function}")
                        d_loss_fake_accum = d_loss_fake_accum + d_loss_fake
                        d_loss_fake_aux_accum = d_loss_fake_aux_accum + F.cross_entropy(plane_preds, labs_encoded, reduction='mean')
                        with torch.no_grad():
                            fake_logit_sum[t_idx] += logits.mean(); fake_count[t_idx] += 1
                        x_3d_prev = x_3d.detach()
                    d_loss_real_mean = d_loss_real_accum / max(1, len(t_indices))
                    d_loss_real_aux_mean = d_loss_real_aux_accum / max(1, len(t_indices))
                    d_loss_fake_mean = d_loss_fake_accum / max(1, len(t_indices))
                    d_loss_fake_aux_mean = d_loss_fake_aux_accum / max(1, len(t_indices))

                # Lazy R1
                d_reg = torch.zeros((), device=device)
                if args.loss_function != "wgan" and (lazy_reg is None or global_step % lazy_reg == 0):
                    real_mask = (real_score == 1.0)
                    if real_mask.any():
                        x_t_reg = x_t[real_mask].to(torch.float32).requires_grad_(True)
                        x_tp1_reg = x_tp1[real_mask].to(torch.float32)
                        t_reg = t_real[real_mask]
                        labs_reg = plane_labels[real_mask]
                        D_real_reg, _ = netD(x_t_reg, t_reg, labs_reg, x_tp1_reg)
                        D_real_reg_sum = D_real_reg.sum()
                        grad = torch.autograd.grad(D_real_reg_sum, x_t_reg, create_graph=True)[0]
                        d_reg = (grad.view(grad.size(0), -1).norm(2, dim=1) ** 2).mean()
                        d_reg = d_reg * (float(getattr(args, 'r1_gamma', 0.5)) / 2)

                # calculate gradient penalty (for the case of using wgan loss)
                if args.loss_function == "wgan" and (lazy_reg is None or global_step % lazy_reg == 0):
                        continue # needs work
                        alpha = torch.rand(x_t.size(0), 1, 1, 1, device=device)
                        interpolates = (alpha * x_t.data + ((1 - alpha) * x_fake.data)).requires_grad_(True)
                        disc_interpolates, _ = netD(interpolates, t_real, plane_labels, x_tp1)
                        gradients = torch.autograd.grad(
                            outputs=disc_interpolates,
                            inputs=interpolates,
                            grad_outputs=torch.ones_like(disc_interpolates, device=device),
                            create_graph=True,
                            retain_graph=True,
                        )[0]
                        gradients = gradients.view(gradients.size(0), -1)
                        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
                        d_reg = gradient_penalty * float(getattr(args, 'gp_gamma', 10.0))

                d_total = d_loss_real_mean + d_loss_fake_mean + d_reg + aux_classif_weight * (d_loss_real_aux_mean + d_loss_fake_aux_mean)
                scalerD.scale(d_total).backward()
                scalerD.step(optD); scalerD.update()

            # G update (optional K-step unroll)
            for p in netD.parameters(): p.requires_grad_(False)
            optG.zero_grad(set_to_none=True)
            autocast_ctx = autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled) if amp_enabled else nullcontext()
            with autocast_ctx:
                x_3d_prev = create_random_3d_noise(args.generated_images, args.num_channels, args.image_size, args.image_size, args.image_size, device)
                g_loss_accum = 0.0
                steps_list = t_indices; S = len(steps_list)
                latent_z = torch.randn(args.generated_images, args.nz, device=device)
                for s, t_idx in enumerate(steps_list):
                    t_vec = torch.full((args.generated_images,), t_idx, dtype=torch.int64, device=device)
                    x0_pred = netG(x_3d_prev, t_vec, latent_z, tanh_temp)
                    x_3d = sample_posterior(pos_coeff, x0_pred, x_3d_prev, t_vec)
                    max_size = x_3d.shape[-1]
                    idx_mat = create_balanced_slice_indices(args.generated_images, slices_per_sample, max_size, device=x_3d.device, strategy=slice_strategy)
                    cur_x, lab_x = extract_plane_slices_controlled(x_3d, 'x', slice_indices_matrix=idx_mat)
                    prev_x, _    = extract_plane_slices_controlled(x_3d_prev, 'x', slice_indices_matrix=idx_mat)
                    cur_y, lab_y = extract_plane_slices_controlled(x_3d, 'y', slice_indices_matrix=idx_mat)
                    prev_y, _    = extract_plane_slices_controlled(x_3d_prev, 'y', slice_indices_matrix=idx_mat)
                    cur_z, lab_z = extract_plane_slices_controlled(x_3d, 'z', slice_indices_matrix=idx_mat)
                    prev_z, _    = extract_plane_slices_controlled(x_3d_prev, 'z', slice_indices_matrix=idx_mat)
                    fake_curr = torch.cat([cur_x, cur_y, cur_z], dim=0)
                    fake_prev = torch.cat([prev_x, prev_y, prev_z], dim=0)
                    labs = torch.cat([lab_x, lab_y, lab_z], dim=0)
                    labs_encoded = F.one_hot(labs, num_classes=3).to(torch.float32)
                    perm = torch.randperm(fake_curr.size(0), device=device)
                    fake_curr = fake_curr[perm]; fake_prev = fake_prev[perm]; labs = labs[perm]; labs_encoded = labs_encoded[perm]
                    t_full = torch.full((fake_curr.size(0),), t_idx, dtype=torch.int64, device=device)
                    def fwd(curr_mb, prev_mb, labs_mb, t_mb):
                        return netD(curr_mb, t_mb, labs_mb, prev_mb)
                    logits, _ = _microbatch_loop(fake_curr, fake_prev.detach(), labs, t_full, mb_slices, fwd)
                    logits = logits.view(-1)
                    if logit_clamp is not None:
                        logits = logits.clamp(min=-float(logit_clamp), max=float(logit_clamp))
                    if args.loss_function == "ns":
                        g_loss = F.softplus(-logits).mean()
                    elif args.loss_function == "hinge":
                        g_loss = -logits.mean()
                    elif args.loss_function == "wgan":
                        g_loss = logits.mean()
                    else:
                        raise ValueError(f"Unknown loss function: {args.loss_function}")
                    g_loss_accum = g_loss_accum + g_loss
                    remaining = S - 1 - s
                    if g_unroll_k > 0 and remaining < g_unroll_k:
                        x_3d_prev = x_3d
                    else:
                        x_3d_prev = x_3d.detach()
                g_total = g_loss_accum / max(1, len(steps_list))
            scalerG.scale(g_total).backward()
            scalerG.unscale_(optG)
            if args.g_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(netG.parameters(), max_norm=g_grad_clip)
            scalerG.step(optG); scalerG.update();
            if use_ema: ema_update()

            # Iteration logging
            global_step += 1
            for t_val in range(args.num_timesteps):
                if real_count[t_val] > 0:
                    experiment.log_metric(f"iter/D_real_logit_mean_t{t_val}", float((real_logit_sum[t_val] / real_count[t_val]).item()), step=global_step)
                if fake_count[t_val] > 0:
                    experiment.log_metric(f"iter/D_fake_logit_mean_t{t_val}", float((fake_logit_sum[t_val] / fake_count[t_val]).item()), step=global_step)
            metrics = {
                'loss/D_total': float(d_total.item()),
                'loss/D_real': float(d_loss_real_mean.item()),
                'loss/D_fake': float(d_loss_fake_mean.item()),
                'loss/D_r1': float(d_reg.item()),
                'loss/G_total': float(g_total.item()),
            }
            log_comet_metrics(experiment, metrics, global_step)
            # log_comet_gradients(experiment, {"netG": netG, "netD": netD}, global_step)
            log_comet_hist_weights(experiment, {"netG": netG, "netD": netD}, global_step)
            log_comet_hist_gradients(experiment, {"netG": netG, "netD": netD}, global_step)
            if getattr(args, 'verbose', True) and isinstance(inner, tqdm):
                inner.set_postfix({k.split('/')[-1]: f"{v:.3f}" for k, v in metrics.items()})

        # Epoch end
        if not getattr(args, 'no_lr_decay', False):
            schedulerG.step(); schedulerD.step()

        # Qualitative & structural eval
        with torch.no_grad():
            eval_G = netG_ema if (use_ema and netG_ema is not None) else netG
            eval_G.eval()
            Bv = max(1, getattr(args, 'eval_n_vols', 2))
            x0 = create_random_3d_noise(Bv, args.num_channels, args.image_size, args.image_size, args.image_size, device)
            x = x0
            for i in reversed(range(args.num_timesteps)):
                t = torch.full((Bv,), i, dtype=torch.int64, device=device)
                latent = torch.randn(Bv, args.nz, device=device)
                x0_pred = eval_G(x, t, latent)
                x = sample_posterior(pos_coeff, x0_pred, x, t).detach()
            gen_vols = x
            log_comet_grid_samples(args, experiment, device, exp_path, eval_G, pos_coeff, epoch)
            # save plots of real samples preview on all directions
            log_preview_real_images(experiment, make_loader(x_dataset), make_loader(y_dataset), make_loader(z_dataset), exp_path, epoch, _apply_low_pass_on_reals, args)
            # images histogram
            log_intensity_stats_and_plot(experiment, next(x_iter), gen_vols, exp_path, epoch)
            # two point correlation function using porsepy
            structural_descriptors_compare(next(x_iter), gen_vols, experiment=experiment, exp_path=exp_path, epoch=epoch, max_slices_per_volume=args.batch_size)
            # porosity
            def _gather_real_por(loader, take_batches=1):
                vals = []; it = iter(loader)
                for _ in range(take_batches):
                    try: imgs = next(it).to(device)
                    except StopIteration: break
                    vals.append(_porosity_2d(imgs))
                return torch.cat(vals, dim=0) if vals else torch.empty(0, device=device)
            por_real = torch.cat([_gather_real_por(y_loader), _gather_real_por(y_loader), _gather_real_por(z_loader)], dim=0)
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
            if use_ema and netG_ema is not None:
                ckpt['netG_ema_dict'] = netG_ema.state_dict()
            torch.save(ckpt, os.path.join(exp_path, 'content.pth'))
            # also log latest G weights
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
        g.add_argument('--exp', type=str, default='mp_boom_exp', help='Experiment name; used in comet logging/checkpoints.')
        g.add_argument('--seed', type=int, default=1024, help='Random seed.')
        add_bool_arg(g, 'deterministic', False, 'Enable deterministic/cuDNN-safe ops (slower).')
        add_bool_arg(g, 'resume', False, 'Resume from latest checkpoint in the experiment directory.')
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
            'x': glob('/export/home/aaouf/workspace/images/lemmens_slices/slice_x*'),
            'y': glob('/export/home/aaouf/workspace/images/lemmens_slices/slice_y*'),
            'z': glob('/export/home/aaouf/workspace/images/lemmens_slices/slice_z*'),
        }, help='Dict axis->list of TIFF paths.')
        g.add_argument('--crops_per_image', type=int, default=100, help='Random crops per source image per epoch (per axis).')
        # 3D→2D Slicing (what D sees)
        g = p.add_argument_group('3D→2D Slicing (Discriminator view)')
        g.add_argument('--num_slices_per_direction', type=int, default=8, help='# slices drawn along each axis per volume.')
        g.add_argument('--slice_sampling_strategy', type=str, default='stratified', choices=['random', 'uniform', 'stratified'], help='How slice indices are chosen within a volume.')
        g.add_argument('--slices_microbatch', type=int, default=2048, help='Microbatch size of slices fed to D (stability knob).')

        # ──────────────────────────────
        # Latent & Temporal Conditioning
        # ──────────────────────────────
        g = p.add_argument_group('Latent & Temporal Conditioning')
        g.add_argument('--nz', type=int, default=100, help='Latent z dimensionality for the diffusion process.')
        g.add_argument('--t_emb_dim', type=int, default=256, help='Time-embedding dimension (used in G and D blocks).')
        g.add_argument('--t_subsample', type=int, default=1, help='Stride over diffusion timesteps when sweeping D (1=all).')
        g.add_argument('--g_unroll_k', type=int, default=0, help='Timesteps to keep in graph (0=disabled).')
        add_bool_arg(g, 'conditional', True, 'Generator enables noise/time conditioning.')
        g.add_argument('--embedding_type', type=str, default='positional', choices=['positional', 'fourier'], help='Generator time embedding type.')
        g.add_argument('--fourier_scale', type=float, default=16.0, help='Generator fourier embedding scale (if fourier).')
        g.add_argument('--z_emb_dim', type=int, default=128, help='Generator dimensionality of z embedding for conditioning.')

        # ──────────────────────────────
        # Generator Architecture (only G)
        # ──────────────────────────────
        g = p.add_argument_group('Generator Architecture')
        g.add_argument('--num_channels_dae', type=int, default=16, help='G: initial channels in denoising backbone.')
        g.add_argument('--ch_mult', nargs='+', type=int, default=[1, 2, 2, 4], help='G per-stage channel multipliers.')
        g.add_argument('--num_res_blocks', type=int, default=2, help='G ResNet blocks per resolution stage.')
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
        add_bool_arg(g, 'use_ema', False, 'Exponential moving average of G for sampling.')
        g.add_argument('--ema_decay', type=float, default=0.9999, help='EMA decay for generator weights.')

        # ──────────────────────────────
        # Generator Output Schedule (tanh temperature)
        # ──────────────────────────────
        g = p.add_argument_group('Generator Output Schedule')
        add_bool_arg(g, 'not_use_tanh', False, 'G removes final tanh (linear output); clamp only when saving.')
        g.add_argument('--tanh_temp_start', type=float, default=0.4, help='Start temperature L for tanh(L·x) on G logits.')
        g.add_argument('--tanh_temp_inc_till', type=float, default=15.0, help='Epoch when tanh(L·x) anneals to tanh(x).')

        # ──────────────────────────────
        # Discriminator Controls & Aux Tasks
        # (D channels are defined inside the D class; no width flag here)
        # ──────────────────────────────
        g = p.add_argument_group('Discriminator Controls & Aux')
        g.add_argument('--ngf', type=int, default=64, help='[D ONLY] Base channel multiplier for discriminator.')
        add_bool_arg(g, 'use_sn_D', True, 'Apply Spectral Normalization to all Conv/Linear in D.')
        add_bool_arg(g, 'predict_plane', False, 'Add plane prediction output in D (auxiliary head).')
        g.add_argument('--loss_auxiliary_weight_start', type=float, default=0.0, help='Start weight for D plane-prediction CE loss.')
        g.add_argument('--loss_auxiliary_weight_end', type=float, default=0.2, help='End weight for D plane-prediction CE loss.')
        g.add_argument('--loss_auxiliary_inc_till', type=float, default=0.1, help='Epoch when aux loss reaches full weight (linear ramp).')
        # g.add_argument('--loss_auxiliary_smooth', type=float, default=0.1, help='(optional) label smoothing for plane CE.')

        # ──────────────────────────────
        # Diffusion Schedule (noise)
        # ──────────────────────────────
        g = p.add_argument_group('Diffusion Schedule')
        g.add_argument('--num_timesteps', type=int, default=8, help='Number of diffusion steps (T).')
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
        g.add_argument('--warmup_steps', type=int, default=0, help='Linear LR warmup steps at start of training.')
        g.add_argument('--beta1', type=float, default=0.5, help='Adam β1.')
        g.add_argument('--beta2', type=float, default=0.9, help='Adam β2.')
        g.add_argument('--num_epoch', type=int, default=1200, help='Max training epochs.')
        g.add_argument('--batch_size', type=int, default=16, help='Nominal batch size (slice loader may override).')
        g.add_argument('--generated_images', type=int, default=2, help='# volumes generated per training iteration.')
        g.add_argument('--d_steps', type=int, default=5, help='Discriminator updates per iteration.')

        # ──────────────────────────────
        # Regularization & Stability
        # ──────────────────────────────
        g = p.add_argument_group('Regularization & Stability')
        g.add_argument('--r1_gamma', type=float, default=18, help='R1 penalty strength on real images (zero-centered grad penalty) to D.')
        g.add_argument('--lazy_reg', type=int, default=10, help='Lazy regularization period for R1.')
        g.add_argument('--g_grad_clip', type=float, default=1, help='Gradient norm clip for G (0 or <0 to disable).')
        g.add_argument('--logit_clamp', type=float, default=12, help='Safety clamp for D logits (diagnostic; avoid relying on it).')

        # ──────────────────────────────
        # Augmentation: Low-pass Curriculum (+ DiffAug)
        # ──────────────────────────────
        g = p.add_argument_group('Augmentation')
        add_bool_arg(g, 'use_diffaug', False, 'Light DiffAug (flips/transpose) applied symmetrically in D.')
        add_bool_arg(g, 'low_pass', True, 'Enable light Gaussian low-pass on REAL images only.')
        g.add_argument('--low_pass_ch1', type=int, default=4, help='Epoch checkpoint 1 (end of level-2 blur).')
        g.add_argument('--low_pass_ch2', type=int, default=6, help='Epoch checkpoint 2 (end of level-1 blur).')
        g.add_argument('--low_pass_sigma_lvl2', type=float, default=0.7, help='Sigma for level-2 (earliest stage) blur; keep mild (<=1.0).')
        g.add_argument('--low_pass_sigma_lvl1', type=float, default=0.4, help='Sigma for level-1 (middle stage) blur; very light (<=0.6).')
        g.add_argument('--low_pass_p_clean_pre', type=float, default=0.5, help='P(keep REAL image clean) before ch1.')
        g.add_argument('--low_pass_p_clean_mid', type=float, default=0.15, help='P(keep REAL image clean) between ch1 and ch2.')

        # ──────────────────────────────
        # Evaluation & Checkpoints
        # ──────────────────────────────
        g = p.add_argument_group('Evaluation & Checkpoints')
        g.add_argument('--eval_n_vols', type=int, default=2, help='Volumes to generate for eval/plots.')
        g.add_argument('--save_ckpt_every', type=int, default=100, help='Checkpoint save interval (epochs).')

        # ──────────────────────────────
        # Optional Postprocess
        # ──────────────────────────────
        g = p.add_argument_group('Optional Postprocess')
        g.add_argument('--two_phase_threshold', type=float, default=-0.2, help='If set, apply 2-phase threshold at this value for logging only.')

        return p

    args = build_argparser().parse_args()
    train(args)
