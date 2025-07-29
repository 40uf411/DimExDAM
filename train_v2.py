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

# Set environment variables for temporary directories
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

# Now import everything else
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


def copy_source(file, output_dir):
    shutil.copyfile(file, os.path.join(output_dir, os.path.basename(file)))

def var_func_vp(t, beta_min, beta_max):
    log_mean_coeff = -0.25 * t ** 2 * \
        (beta_max - beta_min) - 0.5 * t * beta_min
    var = 1. - torch.exp(2. * log_mean_coeff)
    return var

def var_func_geometric(t, beta_min, beta_max):
    return beta_min * ((beta_max / beta_min) ** t)

def extract(input, t, shape):
    out = torch.gather(input, 0, t)
    reshape = [shape[0]] + [1] * (len(shape) - 1)
    out = out.reshape(*reshape)
    return out

def get_time_schedule(args, device):
    n = args.num_timesteps + 1
    eps_small = 1e-3
    # linspace excludes the endpoint by default=False, so this is [0,1]
    t = torch.linspace(0., 1., steps=n, device=device)
    # scale into (eps_small, 1-eps_small)
    return t * (1. - eps_small) + eps_small

def get_sigma_schedule(args, device):
    t = get_time_schedule(args, device)
    beta_min, beta_max = args.beta_min, args.beta_max
    if args.use_geometric:
        var = var_func_geometric(t, beta_min, beta_max)
    else:
        var = var_func_vp(t, beta_min, beta_max)
    alpha_bar = 1.0 - var
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    tiny = torch.tensor(1e-8, device=device)
    betas = torch.cat([tiny[None], betas], dim=0).float()
    sigmas = torch.sqrt(betas)
    a_s = torch.sqrt(1 - betas)
    return sigmas, a_s, betas


class Diffusion_Coefficients():
    def __init__(self, args, device):
        self.sigmas, self.a_s, _ = get_sigma_schedule(args, device=device)
        self.a_s_cum = torch.cumprod(self.a_s, dim=0).to(device)
        self.sigmas_cum = torch.sqrt(1 - self.a_s_cum**2).to(device)
        self.a_s_prev = self.a_s.clone()
        self.a_s_prev[-1] = 1

def q_sample(coeff, x_start, t, *, noise=None):
    """
    Diffuse the data (t == 0 means diffused for t step)
    """
    if noise is None:
        noise = torch.randn_like(x_start)
    x_t = extract(coeff.a_s_cum, t, x_start.shape) * x_start + \
        extract(coeff.sigmas_cum, t, x_start.shape) * noise
    return x_t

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

class Posterior_Coefficients():
    def __init__(self, args, device):
        _, _, self.betas = get_sigma_schedule(args, device=device)
        # we don't need the zeros
        self.betas = self.betas.type(torch.float32)[1:]
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, 0)
        self.alphas_cumprod_prev = torch.cat(
            (torch.tensor([1.], dtype=torch.float32,
             device=device), self.alphas_cumprod[:-1]), 0
        )
        self.posterior_variance = self.betas * \
            (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.rsqrt(self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(
            1 / self.alphas_cumprod - 1)
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1 - self.alphas_cumprod))
        self.posterior_mean_coef2 = (
            (1 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1 - self.alphas_cumprod))
        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20))

def sample_posterior(coefficients, x_0, x_t, t):
    def q_posterior(x_0, x_t, t):
        mean = (
            extract(coefficients.posterior_mean_coef1, t, x_t.shape) * x_0
            + extract(coefficients.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var = extract(coefficients.posterior_variance, t, x_t.shape)
        log_var_clipped = extract(
            coefficients.posterior_log_variance_clipped, t, x_t.shape)
        return mean, var, log_var_clipped

    def p_sample(x_0, x_t, t):
        mean, _, log_var = q_posterior(x_0, x_t, t)
        noise = torch.randn_like(x_t)
        nonzero_mask = (1 - (t == 0).type(torch.float32))
        if len(nonzero_mask.shape) == 1:
            nonzero_mask = nonzero_mask[:, None, None, None, None]
        else:
            nonzero_mask = nonzero_mask[:, None, None, None]  # For 2D
        return mean + nonzero_mask * torch.exp(0.5 * log_var) * noise
    sample_x_pos = p_sample(x_0, x_t, t)
    return sample_x_pos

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

# comet logging functions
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


def generator_step(args, device, netG, optG, scalerG, netD, pos_coeff, x_3d_prev, t_exp, t):
    from score_sde.models.utils import extract_plane_slices
    gen_loss = 0.
    netG.zero_grad()
    x_3d = denoising_step(args, device, netG, pos_coeff, x_3d_prev, t_exp)
    indices = torch.randint(0, args.image_size, (args.slices_per_axis,), device=device)
    cur_x, labels = extract_plane_slices(x_3d, 'x', args.slices_per_axis, indices)
    prev_x, _ = extract_plane_slices(x_3d_prev, 'x', args.slices_per_axis, indices)
    out_fake_G = netD(cur_x, t, labels, prev_x).view(-1)
    if args.loss_type == 'non-saturating':
        gen_loss += F.softplus(-out_fake_G).mean()
    elif args.loss_type == 'wgan':
        gen_loss += -out_fake_G.mean()
    elif args.loss_type == 'hinge':
        gen_loss += -out_fake_G.mean() 
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    scalerG.scale(gen_loss).backward()
    scalerG.step(optG)
    scalerG.update()
    if args.ema:
        optG.swap_parameters_with_ema(store_params_in_ema=True)
    return x_3d,gen_loss

def discriminator_fake_step(args, x_3d, x_3d_prev, t, netD, optD, scalerD, device):
    from score_sde.models.utils import extract_plane_slices
    netD.zero_grad()
    indices = torch.randint(0, args.image_size, (args.slices_per_axis,), device=device)
    cur_x, labels = extract_plane_slices(x_3d, 'x', args.slices_per_axis, indices)
    prev_x, _ = extract_plane_slices(x_3d_prev, 'x', args.slices_per_axis, indices)
    out_fake_x = netD(cur_x.detach(), t, labels, prev_x.detach()).view(-1)
    if args.loss_type == 'non-saturating':
        loss_fake = F.softplus(out_fake_x).mean()
    elif args.loss_type == 'wgan':
        loss_fake = out_fake_x.mean()
    elif args.loss_type == 'hinge':
        loss_fake = F.relu(1. + out_fake_x).mean()
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    scalerD.scale(loss_fake).backward()
    scalerD.step(optD)
    scalerD.update()
    return loss_fake

def discriminator_real_step(args, device, real_data, real_labels, coeff, iteration, t, netD, optD, scalerD):
    netD.zero_grad()
    x_t, x_tp1 = q_sample_pairs(coeff, real_data, t)
    if args.lazy_reg is not None and iteration % args.lazy_reg == 0:
        x_t.requires_grad_()
    out_real = netD(x_t, t, real_labels, x_tp1.detach()).view(-1)
    if args.loss_type == 'non-saturating':
        loss_real = F.softplus(-out_real).mean()
    elif args.loss_type == 'wgan':
        loss_real = -out_real.mean()
    elif args.loss_type == 'hinge':
        loss_real = F.relu(0.9 - out_real).mean()
    else:
        raise ValueError(f"Unknown loss type: {args.loss_type}")
    if args.lazy_reg is not None and iteration % args.lazy_reg == 0:
        if args.regularization_type == 'r1':
            grad_real = torch.autograd.grad(outputs=out_real.sum(), inputs=x_t, create_graph=True)[0]
            r1_penalty = (grad_real.square().sum([1,2,3])).mean()
            loss_real = loss_real + args.r1_gamma / 2 * r1_penalty
        elif args.regularization_type == 'gp':
            x_real, _ = q_sample_pairs(coeff, real_data, t)
            with torch.no_grad():
                x_fake = netD(x_t, t, real_labels, x_tp1.detach())
            alpha = torch.rand(x_real.size(0), 1, 1, 1, device=device)
            x_hat = (alpha * x_real + (1 - alpha) * x_fake).requires_grad_(True)
            d_hat = netD(x_hat, t, real_labels, x_tp1.detach()).view(-1)
            grad = torch.autograd.grad(outputs=d_hat.sum(), inputs=x_hat, create_graph=True)[0]
            grad_norm = grad.view(x_hat.size(0), -1).norm(2, dim=1)
            gp = args.gp_lambda * ((grad_norm - 1) ** 2).mean()
            loss_real = loss_real + gp
        else:
            raise ValueError(f"Unknown regularization type: {args.regularization_type}")
    scalerD.scale(loss_real).backward()
    scalerD.step(optD)
    scalerD.update()
    return loss_real

def denoising_step(args, device, netG, pos_coeff, x_3d_prev, t):
    z = torch.randn(args.batch_size, args.nz, device=device)
    device_type = device.type if hasattr(device, 'type') else str(device).split(':')[0]
    print(t)
    print(x_3d_prev.shape, x_3d_prev.dtype, x_3d_prev.max().item(), x_3d_prev.min().item())
    with autocast(device_type, dtype=torch.float16):
        x0 = netG(x_3d_prev, t, z)
    print(x0.shape, x0.dtype, x0.max().item(), x0.min().item())
    x_3d = sample_posterior(pos_coeff, x0, x_3d_prev, t)#.detach()
    return x_3d

def get_models(args, device):
    netG = NCSNpp(args).to(device)
    optG = optim.Adam(netG.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    if args.ema:
        optG = EMA(optG, ema_decay=args.ema_rate)
    scalerG = GradScaler()

    if args.image_size < 64:
        netD = Discriminator_small(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)).to(device)
    else:
        netD = Discriminator_large(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)).to(device)
    optD = optim.Adam(netD.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))
    scalerD = GradScaler()
    return netG,optG,scalerG,netD,optD,scalerD

# function that takes a batch from the dataloader and then saves all the images in a grid
def save_images_grid(images, filename="tmp.png"):
    if isinstance(images, torch.Tensor):
        imgs = images
    else:
        imgs = torch.tensor(images)
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(1)
    grid = torchvision.utils.make_grid(imgs, nrow=8, normalize=True, scale_each=True)
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    torchvision.utils.save_image(grid, filename)

# TRAINING FUNCTION
def train(args):
    experiment = comet_ml.Experiment(project_name=os.environ.get("COMET_PROJECT"),workspace=os.environ.get("COMET_WORKSPACE"))
    experiment.log_parameters(vars(args))
    experiment.set_name(args.exp)
    
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = True
        torch.cuda.manual_seed_all(args.seed)

    parent_dir = "./saved_info/dd_gan_3d/{}".format(args.dataset)
    exp_path = os.path.join(parent_dir, args.exp)
    if not os.path.exists(exp_path):
        os.makedirs(exp_path)
        copy_source(__file__, exp_path)
        shutil.copytree('score_sde/models', os.path.join(exp_path, 'score_sde/models'))

    planes = ['x', 'y', 'z']
    planes_by_index = {i: plane for i, plane in enumerate(planes)}
    data_loaders = {}
    data_iters = {}
    
    dataset = MSSliceDataset(args.data_paths, crop_size=args.image_size, crops_per_image=args.crops_per_image, scale_factor=args.scale_factor, return_range='-11', deterministic=True, seed=args.seed)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
    try:
        images = next(iter(data_loaders))
        save_images_grid(images, filename=f"{exp_path}/gp_images.png")
    except StopIteration:
            pass

    netG, optG, scalerG, netD, optD, scalerD = get_models(args, device)
    
    coeff = Diffusion_Coefficients(args, device)
    pos_coeff = Posterior_Coefficients(args, device)
    
    for epoch in range(args.num_epochs):
        for iteration, (x, y) in enumerate(data_loader):
            real_data = x.to(device, non_blocking=True)
            real_labels = y.to(device, non_blocking=True)
            errG_total = 0
            errD_real_total = 0
            errD_fake_total = 0
            x_3d = create_random_3d_noise(args.batch_size, args.num_channels, args.image_size, args.image_size, args.image_size, device)
            x_3d_prev = x_3d
            # old_id = id(x_3d)
            for t_idx in reversed(range(0, args.num_timesteps)):
                t = torch.full((args.batch_size,), t_idx, dtype=torch.int64, device=device)
                t_fake = torch.full((args.slices_per_axis,), t_idx, dtype=torch.int64, device=device)
                with torch.no_grad():
                    x_3d = denoising_step(args, device, netG, pos_coeff, x_3d_prev, t)
                # --- Discriminator Real data update ---
                errD_real_total += discriminator_real_step(args, device, real_data, real_labels, coeff, iteration, t, netD, optD, scalerD).item()
                # --- Discriminator Fake data update ---
                errD_fake_total += discriminator_fake_step(args, x_3d, x_3d_prev, t_fake, netD, optD, scalerD, device).item()
                # --- Generator update ---
                if args.discriminator_update_frequency > 0 and iteration % args.discriminator_update_frequency != 0:
                    continue
                x_3d, gen_loss = generator_step(args, device, netG, optG, scalerG, netD, pos_coeff, x_3d_prev, t, t_fake)
                errG_total += gen_loss.item()
                # Update for next timestep
                x_3d_prev = x_3d.detach()
            # --- Logging ---
            log_comet_metrics(experiment, {
                "G_loss": errG_total / args.num_timesteps,
                "D_loss_real": errD_real_total / args.num_timesteps,
                "D_loss_fake": errD_fake_total / args.num_timesteps
            }, epoch * args.iter_per_epoch + iteration)  # type: ignore
            log_comet_gradients(experiment, {"G": netG}, epoch * args.iter_per_epoch + iteration)
        save_log_comet_grid_samples(args, experiment, device, exp_path, netG, pos_coeff, epoch)
        if epoch % args.log_interval == 0:
            log_comet_models(experiment, netG, exp_path, epoch)
    experiment.end()

if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan 3d parameters')
    
    parser.add_argument('--exp', default='experiment_3d_gen', help='name of experiment')
    parser.add_argument('--seed', type=int, default=1024, help='seed used for initialization')
    
    parser.add_argument('--dataset', default='custom', help='name of dataset')
    parser.add_argument('--image_size', type=int, default=64)
    parser.add_argument('--scale_factor', type=float, default=1.0, help='scale factor for image resizing')
    parser.add_argument('--data_paths', help='paths to the images of dataset', default={
        'x': ['/export/home/aaouf/workspace/images/illite_slices/slice_xy_center.tiff'],
        'y': ['/export/home/aaouf/workspace/images/illite_slices/slice_xz_center.tiff'],
        'z': ['/export/home/aaouf/workspace/images/illite_slices/slice_yz_center.tiff']
    })
    
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--iter_per_epoch', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--crops_per_image', type=int, default=10, help='number of crops per image extracted from each image in the dataset')
    parser.add_argument('--slices_per_axis', type=int, default=32)
    parser.add_argument('--num_timesteps', type=int, default=2)
    parser.add_argument('--use_checkpoint', action='store_true', default=False, help='use checkpointing to save memory')
    parser.add_argument('--discriminator_update_frequency', type=int, default=0, help='ratio of discriminator updates to generator updates; similar to WGAN')

    parser.add_argument('--lr_g', type=float, default=1.5e-4, help='learning rate g')
    parser.add_argument('--lr_d', type=float, default=1e-4, help='learning rate d')
    parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam')
    parser.add_argument('--beta2', type=float, default=0.9, help='beta2 for adam')
    
    parser.add_argument('--dropout', type=float, default=0.1, help='drop-out rate')
    parser.add_argument('--loss_type', type=str, default='hinge', help='hinge, non-saturating, wgan')
    parser.add_argument('--regularization_type', type=str, default='r1', help='r1, gp')
    parser.add_argument('--gp_lambda', type=float, default=10.0, help='lambda for gradient penalty')
    parser.add_argument('--r1_gamma', type=float, default=15.0, help='coef for r1 reg')
    parser.add_argument('--lazy_reg', type=int, default=1, help='lazy regulariation.')
    
    parser.add_argument('--num_channels_dae', type=int, default=32, help='number of initial channels in denosing model')
    parser.add_argument('--ch_mult', nargs='+', type=int, default=[1, 2, 3, 4], help='channel multiplier')
    parser.add_argument('--num_res_blocks', type=int, default=2, help='number of resnet blocks per scale')
    parser.add_argument('--resblock_type', default='biggan', help='style of resnet block, choice in biggan and ddpm')

    # params for perceptual loss / currently not used
    parser.add_argument('--model', type=str, default="vgg19", help='model version')
    parser.add_argument('--layers', nargs='+', type=int, default=[8, 22, 17], help='layers to use')
    parser.add_argument('--used_weights', default="DEFAULT", help='weights to use')
    parser.add_argument('--shift', type=int, default=2, help='shift for cropping')
    parser.add_argument('--reduction_vgg', default='mean', help='reduction for vgg loss')
    parser.add_argument('--reduction_tv', default='mean', help='reduction for tv loss')
    parser.add_argument('--reduction_mse', default='mean', help='reduction for mse loss')
    parser.add_argument('--loss_weights', nargs='+', type=float, default=[0.0001, 0.0001, 0.0], help='loss weights')
    
    parser.add_argument('--centered', action='store_false', default=False, help='-1,1 scale')
    parser.add_argument('--num_channels', type=int, default=1, help='channel of image')
    parser.add_argument('--resamp_with_conv', action='store_false', default=True, help='always up/down sampling with conv')
    parser.add_argument('--fir', action='store_false', default=True, help='FIR')
    parser.add_argument('--fir_kernel', default=[1, 3, 3, 1], help='FIR kernel')
    parser.add_argument('--skip_rescale', action='store_false', default=True, help='skip rescale')
    parser.add_argument('--use_geometric', action='store_true', default=False)
    parser.add_argument('--beta_min', type=float, default=0.1, help='beta_min for diffusion')
    parser.add_argument('--beta_max', type=float, default=20., help='beta_max for diffusion')
    parser.add_argument('--attn_resolutions', default=[16,], help='resolution of applying attention')
    parser.add_argument('--conditional', action='store_false', default=True, help='noise conditional')
    parser.add_argument('--not_use_tanh', action='store_true', default=False)  
    parser.add_argument('--progressive', type=str, default='none', choices=['none', 'output_skip', 'residual'], help='progressive type for output')
    parser.add_argument('--progressive_input', type=str, default='residual', choices=['none', 'input_skip', 'residual'], help='progressive type for input')
    parser.add_argument('--progressive_combine', type=str, default='sum', choices=['sum', 'cat'], help='progressive combine method.')
    parser.add_argument('--embedding_type', type=str, default='positional', choices=['positional', 'fourier'], help='type of time embedding')
    parser.add_argument('--fourier_scale', type=float, default=16., help='scale of fourier transform')
    parser.add_argument('--ngf', type=int, default=64)
    parser.add_argument('--nz', type=int, default=100)
    parser.add_argument('--n_mlp', type=int, default=3, help='number of mlp layers for z')
    parser.add_argument('--z_emb_dim', type=int, default=256)
    parser.add_argument('--t_emb_dim', type=int, default=256)
    parser.add_argument('--ema', action='store_true', default=False, help='use EMA or not')
    parser.add_argument('--ema_rate', type=float, default=0.999, help='exponential moving average rate')

    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--log_grad_interval', type=int, default=100)
    args = parser.parse_args()
    
    train(args)