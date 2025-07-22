#& Imports
import os
import tempfile

custom_temp_dir = os.path.abspath("./temp")
comet_cache_dir = os.path.abspath("./.comet-cache")
comet_offline_dir = os.path.abspath("./.comet-offline")
for directory in [custom_temp_dir, comet_cache_dir, comet_offline_dir]:
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
tempfile.tempdir = custom_temp_dir
os.environ["TMPDIR"] = custom_temp_dir
os.environ["TEMP"] = custom_temp_dir
os.environ["TMP"] = custom_temp_dir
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

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.multiprocessing import Process
from torch.amp import autocast # type: ignore
from torch.amp.grad_scaler import GradScaler
import torchvision

from datasets_prep.ms_dataset import MSSliceDataset
import shutil

from score_sde.models.discriminator import Discriminator_small, Discriminator_large
from score_sde.models.ncsnpp_generator_adagn import NCSNpp
from score_sde.models.utils import extract_slices_from_3d, create_random_3d_noise
from EMA import EMA

#& Helpers
def copy_source(file, output_dir):
    shutil.copyfile(file, os.path.join(output_dir, os.path.basename(file)))

def get_models(args, device):
    netG = NCSNpp(args).to(device)
    if args.image_size < 96:
        netD = Discriminator_small(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)).to(device)
    else:
        netD = Discriminator_large(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)).to(device)
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))
    optimizerG = optim.Adam(netG.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    if args.use_ema:
        optimizerG = EMA(optimizerG, ema_decay=args.ema_decay)
    schedulerG = torch.optim.lr_scheduler.CosineAnnealingLR(optimizerG, args.num_epoch, eta_min=1e-5)
    schedulerD = torch.optim.lr_scheduler.CosineAnnealingLR(optimizerD, args.num_epoch, eta_min=1e-5)
    device_type = device.type if hasattr(device, 'type') else str(device).split(':')[0]
    scalerG = GradScaler(device_type)
    scalerD = GradScaler(device_type)
    return netG, netD, optimizerG, optimizerD, schedulerG, schedulerD, scalerG, scalerD

class DiffusionCoefficients(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        sigmas, a_s, betas = get_sigma_schedule(args, device=device)

        # Compute a_s_cum and sigmas_cum
        a_s_cum = torch.cumprod(a_s, dim=0)
        sigmas_cum = torch.sqrt(1 - a_s_cum ** 2)

        # Prepare a_s_prev with last value replaced by 1
        a_s_prev = a_s.clone()
        a_s_prev[-1] = 1.0

        # Register buffers
        self.register_buffer('sigmas', sigmas)
        self.register_buffer('a_s', a_s)
        self.register_buffer('betas', betas)
        self.register_buffer('a_s_cum', a_s_cum)
        self.register_buffer('sigmas_cum', sigmas_cum)
        self.register_buffer('a_s_prev', a_s_prev)

def get_sigma_schedule(args, device):
    n_timestep = args.num_timesteps
    beta_min = args.beta_min
    beta_max = args.beta_max
    eps_small = 1e-3

    t = torch.arange(0, n_timestep + 1, dtype=torch.float32, device=device)
    t = t / n_timestep
    t = t * (1. - eps_small) + eps_small

    if args.use_geometric:
        var = var_func_geometric(t, beta_min, beta_max)
    else:
        var = var_func_vp(t, beta_min, beta_max)

    alpha_bars = 1.0 - var
    betas = 1 - alpha_bars[1:] / alpha_bars[:-1]

    first = torch.tensor([1e-8], dtype=betas.dtype, device=device)
    betas = torch.cat((first, betas))
    sigmas = torch.sqrt(betas)
    a_s = torch.sqrt(1 - betas)

    return sigmas, a_s, betas

def var_func_geometric(t, beta_min, beta_max):
    return beta_min * ((beta_max / beta_min) ** t)

def var_func_vp(t, beta_min, beta_max):
    log_mean_coeff = -0.25 * t ** 2 * (beta_max - beta_min) - 0.5 * t * beta_min
    return 1.0 - torch.exp(2.0 * log_mean_coeff)

class Posterior_Coefficients():
    def __init__(self, args, device):
        
        _, _, self.betas = get_sigma_schedule(args, device=device)
        
        #we don't need the zeros
        self.betas = self.betas.type(torch.float32)[1:]
        
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, 0)
        self.alphas_cumprod_prev = torch.cat(
                                    (torch.tensor([1.], dtype=torch.float32,device=device), self.alphas_cumprod[:-1]), 0
                                        )               
        self.posterior_variance = self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.rsqrt(self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1 / self.alphas_cumprod - 1)
        
        self.posterior_mean_coef1 = (self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1 - self.alphas_cumprod))
        self.posterior_mean_coef2 = ((1 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1 - self.alphas_cumprod))
        
        self.posterior_log_variance_clipped = torch.log(self.posterior_variance.clamp(min=1e-20))

def get_time_schedule(args, device):
    n_timestep = args.num_timesteps
    eps_small = 1e-3
    t = torch.arange(0, n_timestep + 1, dtype=torch.float32, device=device)
    t = t / n_timestep
    t = t * (1. - eps_small) + eps_small
    return t

def denoising_step(args, device, netG, pos_coeff, x_3d_prev, t):
    z = torch.randn(args.batch_size, args.nz, device=device)
    device_type = device.type if hasattr(device, 'type') else str(device).split(':')[0]
    print("denoising_step x_3d_prev grad: ", x_3d_prev.grad)
    with autocast(device_type, dtype=torch.float16):
        x0 = netG(x_3d_prev, t, z)
    print("denoising_step x0 grad: ", x0.grad)
    tmp =  sample_posterior(pos_coeff, x0, x_3d_prev, t)#.detach()
    print("denoising_step x_3d grad: ", tmp.grad)
    return tmp


def sample_posterior(coefficients, x_0,x_t, t):
    def q_posterior(x_0, x_t, t):
        mean = (
            extract(coefficients.posterior_mean_coef1, t, x_t.shape) * x_0
            + extract(coefficients.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var = extract(coefficients.posterior_variance, t, x_t.shape)
        log_var_clipped = extract(coefficients.posterior_log_variance_clipped, t, x_t.shape)
        return mean, var, log_var_clipped
    
    def p_sample(x_0, x_t, t):
        mean, _, log_var = q_posterior(x_0, x_t, t)
        noise = torch.randn_like(x_t)
        nonzero_mask = (1 - (t == 0).type(torch.float32))
        return mean + nonzero_mask[:,None,None,None,None] * torch.exp(0.5 * log_var) * noise
    sample_x_pos = p_sample(x_0, x_t, t)
    return sample_x_pos

def extract(input, t, shape):
    # Ensure t is a tensor with proper device and dtype
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, device=input.device, dtype=torch.long)
    elif t.device != input.device:
        t = t.to(input.device)
    
    # Ensure t is long type for indexing
    if t.dtype != torch.long:
        t = t.long()
    
    out = torch.gather(input, 0, t)
    reshape = [shape[0]] + [1] * (len(shape) - 1)
    out = out.reshape(*reshape)
    return out

def q_sample_pairs(coeff, x_start, t):
    """
    Generate a pair of disturbed images for training
    :param x_start: x_0
    :param t: time step t
    :return: x_t, x_{t+1}
    """
    noise = torch.randn_like(x_start)
    x_t = q_sample(coeff, x_start, t)
    x_t_plus_one = extract(coeff.a_s, t+1, x_start.shape) * x_t + \
        extract(coeff.sigmas, t+1, x_start.shape) * noise
    return x_t, x_t_plus_one

def q_sample(coeff, x_start, t, *, noise=None):
    """
    Diffuse the data (t == 0 means diffused for t step)
    """
    if noise is None:
        noise = torch.randn_like(x_start)
    x_t = extract(coeff.a_s_cum, t, x_start.shape) * x_start + \
        extract(coeff.sigmas_cum, t, x_start.shape) * noise
    return x_t


#& Loggers
def get_model_grad_stats(model):
    total2 = 0.0
    count = 0
    per_layer = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        # L2-norm of this param
        norm = p.grad.data.norm(2).item()
        total2 += norm**2
        count += 1
        if name.endswith(".weight") or name.endswith(".bias"):
            layer = name.rsplit(".", 2)[-2]
            per_layer.setdefault(layer, []).append(norm)
    import math
    avg_norm = math.sqrt(total2) / max(1, count)
    layer_norms = {L: sum(vals)/len(vals) for L, vals in per_layer.items()}
    return avg_norm, layer_norms

def log_comet_metrics(experiment, metrics, step):
    """Log metrics to Comet.ml"""
    if experiment:
        for key, value in metrics.items():
            experiment.log_metric(key, value, step=step)

def log_comet_gradients(experiment, models, step):
    """Log gradients to Comet.ml"""
    if experiment:
        for name, model in models.items():
            g_grad_norm, g_layer_grads = get_model_grad_stats(model)
            experiment.log_metric(f"{name}_grad_norm_epoch", g_grad_norm, step=step)
            for layer, norm in g_layer_grads.items():
                experiment.log_metric(f"{name}_layer_{layer}_grad_epoch", norm, step=step)

def log_comet_models(experiment, netG, exp_path, epoch):
    """Log model parameters to Comet.ml"""
    torch.save(netG.state_dict(), os.path.join(exp_path, f'netG_{epoch}.pth'))
    if experiment:
        experiment.log_model(f"netG_epoch_{epoch}", os.path.join(exp_path, f'netG_{epoch}.pth'))

def save_log_comet_grid_samples(args, experiment, device, exp_path, netG, pos_coeff, epoch):
    with torch.no_grad():
        x0 = create_random_3d_noise(
            args.batch_size, args.num_channels,
            args.image_size, args.image_size, args.image_size,
            device
        )
        fake = sample_from_model_3d(pos_coeff, netG, args.num_timesteps, x0, args)
        BS = args.batch_size
        S = 25  # slices per axis in the grid
        for i in range(BS):
            vol = fake[i]  # shape [C, D, H, W]
            grids = {}
            for axis, dim in zip(("depth","height","width"), (1,2,3)):
                idx = torch.linspace(0, vol.shape[dim]-1, S, device=device).long()
                slices = []
                for j in range(S):
                    if dim == 1:  # depth axis - slice along D dimension
                        slice_2d = vol[:, idx[j], :, :]  # [C, H, W]
                    elif dim == 2:  # height axis - slice along H dimension  
                        slice_2d = vol[:, :, idx[j], :]  # [C, D, W]
                    else:  # width axis - slice along W dimension
                        slice_2d = vol[:, :, :, idx[j]]  # [C, D, H]
                    slices.append(slice_2d)
                grids[axis] = torchvision.utils.make_grid(slices, nrow=5, normalize=True)
            for axis, grid in grids.items():
                arr = grid.permute(1,2,0).cpu().numpy()
                path = os.path.join(exp_path, f'gen_sample_{i}_epoch_{epoch}_{axis}.png')
                torchvision.utils.save_image(grid, path, normalize=True)
                experiment.log_image(arr, name=f"{axis}_sample_{i}_epoch_{epoch}")

def sample_from_model_3d(coefficients, generator, n_time, x_init, opt):
    x = x_init
    with torch.no_grad():
        for i in reversed(range(n_time)):
            t = torch.full((x.size(0),), i, dtype=torch.int64).to(x.device)
            t_time = t
            latent_z = torch.randn(x.size(0), opt.nz, device=x.device)
            x_0 = generator(x, t_time, latent_z)
            x_new = sample_posterior(coefficients, x_0, x, t)
            x = x_new.detach()
    return x

#& Training functions
def discriminator_fake_step(args, netD, optD, scalerD, x_3d, x_3d_prev, t_batch, device):
    from score_sde.models.utils import extract_plane_slices
    # x
    indices = torch.randint(0, args.image_size, (args.batch_size,), device=device)
    slices, labels = extract_plane_slices(x_3d, 'x', num_slices=args.batch_size, indices=indices)
    perv_slices, _ = extract_plane_slices(x_3d_prev, 'x', num_slices=args.batch_size, indices=indices)
    out_fake_x = netD(slices, t_batch, labels, perv_slices.detach()).view(-1)
    # y
    indices = torch.randint(0, args.image_size, (args.batch_size,), device=device)
    slices, labels = extract_plane_slices(x_3d, 'y', num_slices=args.batch_size, indices=indices)
    perv_slices, _ = extract_plane_slices(x_3d_prev, 'y', num_slices=args.batch_size, indices=indices)
    out_fake_y = netD(slices, t_batch, labels, perv_slices.detach()).view(-1)
    # z
    indices = torch.randint(0, args.image_size, (args.batch_size,), device=device)
    slices, labels = extract_plane_slices(x_3d, 'z', num_slices=args.batch_size, indices=indices)
    perv_slices, _ = extract_plane_slices(x_3d_prev, 'z', num_slices=args.batch_size, indices=indices)
    out_fake_z = netD(slices, t_batch, labels, perv_slices.detach()).view(-1)
    out_fake = torch.cat([out_fake_x, out_fake_y, out_fake_z], dim=0)
    if args.loss_type == 'non-saturating':
        loss_fake = F.softplus(out_fake).mean()
    elif args.loss_type == 'wgan':
        loss_fake = out_fake.mean()
    elif args.loss_type == 'hinge':
        loss_fake = F.relu(1. + out_fake).mean()
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    loss_fake = loss_fake / 3  # Average loss across three planes
    scalerD.scale(loss_fake).backward()
    scalerD.step(optD)
    scalerD.update()
    return loss_fake.item()

def discriminator_real_step(args, real_data, real_labels, netD, optD, scalerD, t_batch, coeff, device, iteration, epoch):
    x_t, x_tp1 = q_sample_pairs(coeff, real_data, t_batch)
    if args.lazy_reg is not None and iteration % args.lazy_reg == 0:
        x_t.requires_grad_()
    out_real = netD(x_t, t_batch, real_labels, x_tp1.detach()).view(-1)
    if args.loss_type == 'non-saturating':
        loss_real = F.softplus(-out_real).mean()
    elif args.loss_type == 'wgan':
        loss_real = -out_real.mean()
    elif args.loss_type == 'hinge':
        loss_real = F.relu(0.9 - out_real).mean()
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    grad_penalty = 0
    if args.lazy_reg is not None and iteration % args.lazy_reg == 0:
        if args.regularization_type == 'r1':
            grad_real = torch.autograd.grad(outputs=out_real.sum(), inputs=x_t, create_graph=True)[0]
            grad_penalty = (grad_real.square().sum([1,2,3])).mean()
            loss_real = loss_real + args.r1_gamma / 2 * grad_penalty
        elif args.regularization_type == 'gp':
            x_real, _ = q_sample_pairs(coeff, real_data, t_batch)
            with torch.no_grad():
                x_fake = netD(x_t, t_batch, real_labels, x_tp1.detach())
            alpha = torch.rand(x_real.size(0), 1, 1, 1, device=device)
            x_hat = (alpha * x_real + (1 - alpha) * x_fake).requires_grad_(True)
            d_hat = netD(x_hat, t_batch, real_labels, x_tp1.detach()).view(-1)
            grad = torch.autograd.grad(outputs=d_hat.sum(), inputs=x_hat, create_graph=True)[0]
            grad_norm = grad.view(x_hat.size(0), -1).norm(2, dim=1)
            grad_penalty = args.gp_lambda * ((grad_norm - 1) ** 2).mean()
            loss_real = loss_real + grad_penalty
        else:
            raise ValueError(f"Unknown regularization type: {args.regularization_type}")
    scalerD.scale(loss_real).backward()
    scalerD.step(optD)
    scalerD.update()
    return loss_real.item(), grad_penalty.item() if isinstance(grad_penalty, torch.Tensor) else grad_penalty

def generator_step(args, netD, netG, optG, scalerG, x_3d_prev, t_batch, pos_coeff, device):
    from score_sde.models.utils import extract_plane_slices
    x_3d = denoising_step(args, device, netG, pos_coeff, x_3d_prev, t_batch)
    print("x_3d grad: ", x_3d.grad)
    print("x_3d_prev grad: ", x_3d_prev.grad)
    # x
    indices = torch.randint(0, args.image_size, (args.batch_size,), device=device)
    slices, labels = extract_plane_slices(x_3d, 'x', num_slices=args.batch_size, indices=indices)
    perv_slices, _ = extract_plane_slices(x_3d_prev, 'x', num_slices=args.batch_size, indices=indices)
    print("slices grad: ", slices.grad)
    print("prev slices grad: ", perv_slices.grad)
    out_fake_x = netD(slices, t_batch, labels, perv_slices).view(-1)
    # plot the gradient function
    print("Grad func x: ", out_fake_x.grad)
    # y
    indices = torch.randint(0, args.image_size, (args.batch_size,), device=device)
    slices, labels = extract_plane_slices(x_3d, 'y', num_slices=args.batch_size, indices=indices)
    perv_slices, _ = extract_plane_slices(x_3d_prev, 'y', num_slices=args.batch_size, indices=indices)
    out_fake_y = netD(slices, t_batch, labels, perv_slices).view(-1)
    print("Grad func y: ", out_fake_y.grad)
    # z
    indices = torch.randint(0, args.image_size, (args.batch_size,), device=device)
    slices, labels = extract_plane_slices(x_3d, 'z', num_slices=args.batch_size, indices=indices)
    perv_slices, _ = extract_plane_slices(x_3d_prev, 'z', num_slices=args.batch_size, indices=indices)
    out_fake_z = netD(slices, t_batch, labels, perv_slices).view(-1)
    print("Grad func z: ", out_fake_z.grad)
    out_fake_G = torch.cat([out_fake_x, out_fake_y, out_fake_z], dim=0)
    if args.loss_type == 'non-saturating':
        out_fake_G = F.softplus(-out_fake_G).mean()
    
    elif args.loss_type == 'wgan':
        out_fake_G = -out_fake_G.mean()
    elif args.loss_type == 'hinge':
        out_fake_G = -out_fake_G.mean()
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    scalerG.scale(out_fake_G).backward()
    scalerG.step(optG)
    scalerG.update()
    if args.use_ema:
        optG.swap_parameters_with_ema(store_params_in_ema=True)
    return x_3d, out_fake_G

def train(args):
    parent_dir = "./saved_info/dd_gan/{}".format(args.dataset)
    exp_path = os.path.join(parent_dir, args.exp)
    if not os.path.exists(exp_path):
        os.makedirs(exp_path)
        copy_source(__file__, exp_path)
        shutil.copytree('score_sde/models', os.path.join(exp_path, 'score_sde/models'))
    
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    experiment = comet_ml.Experiment(project_name=os.environ.get("COMET_PROJECT"),workspace=os.environ.get("COMET_WORKSPACE"))
    experiment.log_parameters(vars(args))
    experiment.set_name(args.exp)
    
    dataset = MSSliceDataset(args.data_paths, crop_size=args.image_size, crops_per_image=args.crops_per_image, scale_factor=args.scale_factor, return_range='-11', deterministic=True, seed=args.seed)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)

    netG, netD, optimizerG, optimizerD, schedulerG, schedulerD, scalerG, scalerD = get_models(args, device)
    
    coeff = DiffusionCoefficients(args, device)
    pos_coeff = Posterior_Coefficients(args, device)
    T = get_time_schedule(args, device)
    
    if args.resume:
        checkpoint_file = os.path.join(exp_path, 'content.pth')
        checkpoint = torch.load(checkpoint_file, map_location=device)
        init_epoch = checkpoint['epoch']
        epoch = init_epoch
        netG.load_state_dict(checkpoint['netG_dict'])
        # load G
        optimizerG.load_state_dict(checkpoint['optimizerG'])
        schedulerG.load_state_dict(checkpoint['schedulerG'])
        # load D
        netD.load_state_dict(checkpoint['netD_dict'])
        optimizerD.load_state_dict(checkpoint['optimizerD'])
        schedulerD.load_state_dict(checkpoint['schedulerD'])
        global_step = checkpoint['global_step']
        print("=> loaded checkpoint (epoch {})".format(checkpoint['epoch']))
    else:
        global_step, epoch, init_epoch = 0, 0, 0
    
    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, (x, y) in enumerate(data_loader):
            real_data = x.to(device, non_blocking=True)
            real_labels = y.to(device, non_blocking=True)
            errG_total = 0
            errD_real_total = 0
            errD_fake_total = 0
            grad_penalty_total = 0
            x_3d = create_random_3d_noise(args.batch_size, args.num_channels, args.image_size, args.image_size, args.image_size, device)
            x_3d_prev = x_3d
            for t_idx in reversed(range(0, args.num_timesteps)):
                t_batch = torch.full((args.batch_size,), t_idx, dtype=torch.int64, device=device)
                with torch.no_grad():
                    x_3d = denoising_step(args, device, netG, pos_coeff, x_3d_prev, t_batch)
                optimizerD.zero_grad()
                for p in netG.parameters(): p.requires_grad = False
                errD_real, grad_penalty = discriminator_real_step(args, real_data, real_labels, netD, optimizerD, scalerD, t_batch, coeff, device, iteration, epoch)
                errD_real_total += errD_real; grad_penalty_total += grad_penalty
                optimizerD.zero_grad()
                errD_fake_total += discriminator_fake_step(args, netD, optimizerD, scalerD, x_3d, x_3d_prev, t_batch, device)
                if iteration % args.discriminator_update_frequency == 0:
                    optimizerG.zero_grad()
                    for p in netD.parameters(): p.requires_grad = False
                    x_3d, out_fake_G = generator_step(args, netD, netG, optimizerG, scalerG, x_3d_prev, t_batch, pos_coeff, device)
                    errG_total += out_fake_G
                x_3d_prev = x_3d.detach()
            log_comet_metrics(experiment, {
                'AVG G Loss': errG_total / args.num_timesteps,
                'AVG D Real Loss': errD_real_total / args.num_timesteps,
                'AVG D Fake Loss': errD_fake_total / args.num_timesteps,
                'AVG Gradient Penalty': grad_penalty_total / args.num_timesteps,
            }, epoch * len(data_loader) + iteration)
            if iteration % 10 == 0:
                log_comet_gradients(experiment, {"G": netG}, epoch * len(data_loader) + iteration)
        save_log_comet_grid_samples(args, experiment, device, exp_path, netG, pos_coeff, epoch)
        if epoch % args.save_frequency == 0:
            log_comet_models(experiment, netG, exp_path, epoch)
            # torch.save({
            #     'epoch': epoch,
            #     'global_step': global_step,
            #     'netG_dict': netG.state_dict(),
            #     'optimizerG': optimizerG.state_dict(),
            #     'schedulerG': schedulerG.state_dict(),
            #     'netD_dict': netD.state_dict(),
            #     'optimizerD': optimizerD.state_dict(),
            #     'schedulerD': schedulerD.state_dict(),
            # }, os.path.join(exp_path, 'content.pth'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan parameters')
    parser.add_argument('--seed', type=int, default=1024, help='seed used for initialization')

    parser.add_argument('--resume', action='store_true',default=False)
    
    parser.add_argument('--image_size', type=int, default=64, help='size of image')
    parser.add_argument('--num_channels', type=int, default=1, help='channel of image')
    parser.add_argument('--centered', action='store_false', default=True, help='-1,1 scale')
    parser.add_argument('--use_geometric', action='store_true',default=False)
    parser.add_argument('--beta_min', type=float, default= 0.1, help='beta_min for diffusion')
    parser.add_argument('--beta_max', type=float, default=20., help='beta_max for diffusion')
    
    
    parser.add_argument('--num_channels_dae', type=int, default=32, help='number of initial channels in denosing model')
    parser.add_argument('--n_mlp', type=int, default=3, help='number of mlp layers for z')
    parser.add_argument('--ch_mult', nargs='+', type=int, help='channel multiplier', default=[1, 1, 2, 2, 4, 4]) # try 1 2 4 8
    parser.add_argument('--num_res_blocks', type=int, default=2, help='number of resnet blocks per scale')
    parser.add_argument('--attn_resolutions', default=(16,), help='resolution of applying attention')
    parser.add_argument('--dropout', type=float, default=0., help='drop-out rate')
    parser.add_argument('--resamp_with_conv', action='store_false', default=True, help='always up/down sampling with conv')
    parser.add_argument('--conditional', action='store_false', default=True, help='noise conditional')
    parser.add_argument('--fir', action='store_false', default=True, help='FIR')
    parser.add_argument('--fir_kernel', default=[1, 3, 3, 1], help='FIR kernel')
    parser.add_argument('--skip_rescale', action='store_false', default=True, help='skip rescale')
    parser.add_argument('--resblock_type', default='biggan', help='type of resnet block, choice in biggan and ddpm')
    parser.add_argument('--progressive', type=str, default='none', choices=['none', 'output_skip', 'residual'], help='progressive type for output')
    parser.add_argument('--progressive_input', type=str, default='residual', choices=['none', 'input_skip', 'residual'], help='progressive type for input')
    parser.add_argument('--progressive_combine', type=str, default='sum', choices=['sum', 'cat'], help='progressive combine method.')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='maximum gradient norm')
    
    parser.add_argument('--embedding_type', type=str, default='positional', choices=['positional', 'fourier'], help='type of time embedding')
    parser.add_argument('--fourier_scale', type=float, default=16., help='scale of fourier transform')
    parser.add_argument('--not_use_tanh', action='store_true', default=False)
    parser.add_argument('--use_checkpoint', action='store_true', default=False, help='use checkpointing to save memory')

    #generator and training
    parser.add_argument('--exp', default='experiment_illite_128', help='name of experiment')
    parser.add_argument('--crops_per_image', type=int, default=10, help='number of crops per image extracted from each image in the dataset')
    parser.add_argument('--num_slices_per_direction', type=int, default=5, help='number of slices per direction extracted from each 3D volume')
    parser.add_argument('--scale_factor', type=float, default=1.0, help='scale factor for image resizing')
    parser.add_argument('--dataset', type=str, default='2d3d_illite', help='name of the dataset')
    parser.add_argument('--data_paths', help='paths to the images of dataset', default={
        'x': ['/export/home/aaouf/workspace/images/illite_slices/slice_xy_center.tiff'],
        'y': ['/export/home/aaouf/workspace/images/illite_slices/slice_xz_center.tiff'],
        'z': ['/export/home/aaouf/workspace/images/illite_slices/slice_yz_center.tiff']
    })

    parser.add_argument('--nz', type=int, default=100)
    parser.add_argument('--num_timesteps', type=int, default=2)

    parser.add_argument('--z_emb_dim', type=int, default=256) # try 128
    parser.add_argument('--t_emb_dim', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=4, help='input batch size')
    parser.add_argument('--num_epoch', type=int, default=500)
    parser.add_argument('--ngf', type=int, default=64)

    parser.add_argument('--lr_g', type=float, default=2e-4, help='learning rate g') # try lr_g == lr_d
    parser.add_argument('--lr_d', type=float, default=1e-4, help='learning rate d')
    parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam')
    parser.add_argument('--beta2', type=float, default=0.9, help='beta2 for adam')
    parser.add_argument('--no_lr_decay', action='store_true', default=False)

    parser.add_argument('--use_ema', action='store_true', default=False, help='use EMA or not')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='decay rate for EMA')
    
    parser.add_argument('--loss_type', type=str, default='non-saturating', choices=['non-saturating', 'wgan', 'hinge'], help='Type of GAN loss to use for D and G.')
    parser.add_argument('--regularization_type', type=str, default='r1', choices=['r1', 'gp', 'none'], help='Type of regularization for the discriminator.')
    parser.add_argument('--r1_gamma', type=float, default=5.0, help='coef for r1 reg') # try 10
    parser.add_argument('--gp_lambda', type=float, default=10.0, help='coef for gradient penalty (WGAN-GP)') # Add if using GP
    parser.add_argument('--lazy_reg', type=int, default=5, help='lazy regulariation.')

    # Generator/Discriminator Update Frequency & Logging
    parser.add_argument('--discriminator_update_frequency', type=int, default=1, help='How many generator steps to take for each discriminator step.')
    parser.add_argument('--save_frequency', type=int, default=10, help='Frequency (in epochs) to save and log models.')

    ###ddp
    parser.add_argument('--num_proc_node', type=int, default=1, help='The number of nodes in multi node env.')
    parser.add_argument('--num_process_per_node', type=int, default=1, help='number of gpus')
    parser.add_argument('--node_rank', type=int, default=0, help='The index of node.')
    parser.add_argument('--local_rank', type=int, default=0, help='rank of process in the node')
    parser.add_argument('--master_address', type=str, default='127.0.0.1', help='address for master')

    args = parser.parse_args()
    train(args)

