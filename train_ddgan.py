# ---------------------------------------------------------------
# Original code by NVIDIA CORPORATION, heavily modified by AAouf
# ---------------------------------------------------------------
import os
import tempfile

os.environ['TORCH_CUDA_ARCH_LIST'] = "8.0;8.6"

# Setting up comet ai logging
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
import torch
import numpy as np


import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision 

from datasets_prep.ms_dataset import MSSliceDataset

from torch.multiprocessing import Process
import torch.distributed as dist
import shutil

def copy_source(file, output_dir):
    shutil.copyfile(file, os.path.join(output_dir, os.path.basename(file)))
            
def broadcast_params(params):
    for param in params:
        dist.broadcast(param.data, src=0)

#%% Diffusion coefficients 
def var_func_vp(t, beta_min, beta_max):
    log_mean_coeff = -0.25 * t ** 2 * (beta_max - beta_min) - 0.5 * t * beta_min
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
    n_timestep = args.num_timesteps
    eps_small = 1e-3
    t = np.arange(0, n_timestep + 1, dtype=np.float64)
    t = t / n_timestep
    t = torch.from_numpy(t) * (1. - eps_small)  + eps_small
    return t.to(device)

def get_sigma_schedule(args, device):
    n_timestep = args.num_timesteps
    beta_min = args.beta_min
    beta_max = args.beta_max
    eps_small = 1e-3
   
    t = np.arange(0, n_timestep + 1, dtype=np.float64)
    t = t / n_timestep
    t = torch.from_numpy(t) * (1. - eps_small) + eps_small
    
    if args.use_geometric:
        var = var_func_geometric(t, beta_min, beta_max)
    else:
        var = var_func_vp(t, beta_min, beta_max)
    alpha_bars = 1.0 - var
    betas = 1 - alpha_bars[1:] / alpha_bars[:-1]
    
    first = torch.tensor(1e-8)
    betas = torch.cat((first[None], betas)).to(device)
    betas = betas.type(torch.float32)
    sigmas = betas**0.5
    a_s = torch.sqrt(1-betas)
    return sigmas, a_s, betas

class Diffusion_Coefficients():
    def __init__(self, args, device):
                
        self.sigmas, self.a_s, _ = get_sigma_schedule(args, device=device)
        self.a_s_cum = np.cumprod(self.a_s.cpu())
        self.sigmas_cum = np.sqrt(1 - self.a_s_cum ** 2)
        self.a_s_prev = self.a_s.clone()
        self.a_s_prev[-1] = 1
        
        self.a_s_cum = self.a_s_cum.to(device) # type: ignore
        self.sigmas_cum = self.sigmas_cum.to(device)# type: ignore
        self.a_s_prev = self.a_s_prev.to(device)
    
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
#%% posterior sampling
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

def sample_from_model(coefficients, generator, n_time, x_init, T, opt):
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

#%% comet utils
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

def save_log_comet_grid_samples(args, experiment, device, exp_path, netG, pos_coeff, step, real_images):
    # save fake images
    from score_sde.models.utils import create_random_3d_noise
    with torch.no_grad():
        x0 = create_random_3d_noise(args.batch_size, args.num_channels, args.image_size, args.image_size, args.image_size, device)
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
                path = os.path.join(exp_path, f'gen_sample_{i}_step_{step}_{axis}.png')
                torchvision.utils.save_image(grid, path, normalize=True)
                experiment.log_image(arr, name=f"{axis}_sample_{i}_step_{step}")
    # save the real images
    if len(real_images.shape) == 3:
        real_images = real_images.unsqueeze(1)  # [4, 64, 64] → [4, 1, 64, 64]

    grid = torchvision.utils.make_grid(real_images, nrow=5, normalize=True)
    path = os.path.join(exp_path, f'real_images_step_{step}.png')
    torchvision.utils.save_image(grid, path)
    # For comet - ensure proper format
    grid_numpy = grid.cpu().numpy()
    if grid_numpy.shape[0] in [1, 3]:  # CHW format
        grid_numpy = np.transpose(grid_numpy, (1, 2, 0))
    if grid_numpy.shape[2] == 1:  # Grayscale
        grid_numpy = grid_numpy.squeeze(2)
    grid_numpy = (grid_numpy * 255).astype(np.uint8)

    experiment.log_image(grid_numpy, name=f"real_images_step_{step}")

#%%
def compute_discriminator_loss(netD, netG, coeff, pos_coeff, x, y, t_batch, t_slice, x_tp2, batch_size, nz, device, args, global_step):
    """Compute discriminator loss (extracted for cleaner mixed precision)"""
    from score_sde.models.utils import extract_slices_from_3d
    real_data = x.to(device, non_blocking=True)
    real_labels = y.to(device, non_blocking=True)
    
    # Train with real
    x_t, x_tp1 = q_sample_pairs(coeff, real_data, t_batch)
    x_t.requires_grad = True
    D_real = netD(x_t, t_batch, real_labels, x_tp1.detach()).view(-1)
    errD_real = F.softplus(-D_real)
    disc_error = errD_real.mean()
    
    # Gradient penalty
    grad_penalty = 0
    if args.lazy_reg is None or global_step % args.lazy_reg == 0:
        grad_real = torch.autograd.grad(outputs=D_real.sum(), inputs=x_t, create_graph=True)[0]
        grad_penalty = (grad_real.view(grad_real.size(0), -1).norm(2, dim=1) ** 2).mean()
        grad_penalty = args.r1_gamma / 2 * grad_penalty
        disc_error = disc_error + grad_penalty
    
    # Train with fake
    latent_z = torch.randn(batch_size, nz, device=device)
    x_0_predict = netG(x_tp2.detach(), t_batch, latent_z)
    x_pos_sample = sample_posterior(pos_coeff, x_0_predict, x_tp2, t_batch)
    x_0_tp2_slices, x_pos_sample_slices, slice_directions = extract_slices_from_3d(
        x_tp2, x_pos_sample, num_slices_per_direction=5, shuffle=True
    )
    output = netD(x_pos_sample_slices, t_slice, slice_directions, x_0_tp2_slices.detach()).view(-1)
    errD_fake = F.softplus(output)
    disc_error = disc_error + errD_fake.mean()
    
    return disc_error, errD_real.mean(), errD_fake.mean(), grad_penalty

def compute_generator_loss(netG, netD, pos_coeff, x_tp2, t_batch, t_slice, batch_size, nz, device):
    """Compute generator loss (extracted for cleaner mixed precision)"""
    from score_sde.models.utils import extract_slices_from_3d
    latent_z = torch.randn(batch_size, nz, device=device)
    x_0_predict = netG(x_tp2.detach(), t_batch, latent_z)
    x_pos_sample = sample_posterior(pos_coeff, x_0_predict, x_tp2, t_batch)
    x_0_tp2_slices, x_pos_sample_slices, slice_directions = extract_slices_from_3d(
        x_tp2, x_pos_sample, num_slices_per_direction=5, shuffle=True
    )
    output = netD(x_pos_sample_slices, t_slice, slice_directions, x_0_tp2_slices.detach()).view(-1)
    errG = F.softplus(-output)
    return errG.mean()


class OptionalAutocast:
    """Context manager that conditionally applies autocast"""
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.autocast = torch.cuda.amp.autocast() if enabled else None
    
    def __enter__(self):
        if self.enabled:
            return self.autocast.__enter__()  # type: ignore
        return self
    
    def __exit__(self, *args):
        if self.enabled:
            return self.autocast.__exit__(*args)  # type: ignore
        return None

def train(rank, gpu, args):
    from score_sde.models.discriminator import Discriminator_small, Discriminator_large
    from score_sde.models.ncsnpp_generator_adagn import NCSNpp
    from score_sde.models.utils import extract_slices_from_3d, create_random_3d_noise
    from EMA import EMA
    
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device('cuda:{}'.format(gpu))
    
    experiment = comet_ml.Experiment(project_name=os.environ.get("COMET_PROJECT"),workspace=os.environ.get("COMET_WORKSPACE"))
    experiment.log_parameters(vars(args))
    experiment.set_name(args.exp)

    batch_size = args.batch_size
    
    nz = args.nz #latent dimension
    dataset = MSSliceDataset(args.data_paths, crop_size=args.image_size, crops_per_image=args.crops_per_image, scale_factor=args.scale_factor, return_range='-11', deterministic=True, seed=args.seed)
    
    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=args.world_size, rank=rank) # type: ignore
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, sampler=train_sampler, drop_last=True) # type: ignore

    netG = NCSNpp(args).to(device)

    if args.image_size < 64:
        netD = Discriminator_small(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)).to(device)
    else:
        netD = Discriminator_large(nc=args.num_channels, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)).to(device)
    
    broadcast_params(netG.parameters())
    broadcast_params(netD.parameters())

    optimizerD = optim.Adam(netD.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))

    optimizerG = optim.Adam(netG.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))

    if args.use_ema:
        optimizerG = EMA(optimizerG, ema_decay=args.ema_decay)
    
    schedulerG = torch.optim.lr_scheduler.CosineAnnealingLR(optimizerG, args.num_epoch, eta_min=1e-5)
    schedulerD = torch.optim.lr_scheduler.CosineAnnealingLR(optimizerD, args.num_epoch, eta_min=1e-5)
    
    #ddp
    netG = nn.parallel.DistributedDataParallel(netG, device_ids=[gpu])
    netD = nn.parallel.DistributedDataParallel(netD, device_ids=[gpu])
    
    exp = args.exp
    parent_dir = "./saved_info/dd_gan/{}".format(args.dataset)
    exp_path = os.path.join(parent_dir,exp)
    if rank == 0:
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
            copy_source(__file__, exp_path)
            shutil.copytree('score_sde/models', os.path.join(exp_path, 'score_sde/models'))
    
    coeff = Diffusion_Coefficients(args, device)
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

    # autocast system
    if args.use_mixed_precision:
        scalerD = torch.cuda.amp.GradScaler()
        scalerG = torch.cuda.amp.GradScaler()
        print(f"Rank {rank}: Using mixed precision training")
    else:
        print(f"Rank {rank}: Using full precision training")
    autocast_context = OptionalAutocast(enabled=args.use_mixed_precision)
    
    step = 0
    for epoch in range(init_epoch, args.num_epoch+1):
        train_sampler.set_epoch(epoch)
        # start of epoch
        for t_value in reversed(range(args.num_timesteps)):
            t_batch = torch.full((args.batch_size,), t_value, dtype=torch.int64, device=device)
            t_slice = torch.full((args.batch_size*5*3,), t_value, dtype=torch.int64, device=device)
            x_tp2 = create_random_3d_noise(args.batch_size, args.num_channels, args.image_size, args.image_size, args.image_size, device)
            x_pos_sample = x_tp2.clone()
            real_data = None
            for iteration, (x, y) in enumerate(data_loader):
                for p in netD.parameters():  
                    p.requires_grad = True  
                netD.zero_grad()
                real_data = x.to(device, non_blocking=True)
                real_labels = y.to(device, non_blocking=True)
                with autocast_context:
                    disc_error, errD_real, errD_fake, grad_penalty = compute_discriminator_loss(
                        netD, netG, coeff, pos_coeff, real_data, real_labels, t_batch, t_slice, x_tp2, batch_size, nz, device, args, step
                    )
                if args.use_mixed_precision:
                    scalerD.scale(disc_error).backward() # type: ignore
                    # scalerD.unscale_(optimizerD)  # Unscale before clipping
                    # torch.nn.utils.clip_grad_norm_(netD.parameters(), max_norm=1.0)
                    scalerD.step(optimizerD) # type: ignore
                    scalerD.update() # type: ignore
                else:
                    disc_error.backward()
                    optimizerD.step()
                #update G
                errG = torch.tensor(0.0, device=device)
                if args.discriminator_update_frequency > 0 and iteration % args.discriminator_update_frequency == 0:
                    for p in netD.parameters():
                        p.requires_grad = False
                    netG.zero_grad()
                    with autocast_context:
                        errG = compute_generator_loss(netG, netD, pos_coeff, x_tp2, t_batch, t_slice, batch_size, nz, device)
                    if args.use_mixed_precision:
                        scalerG.scale(errG).backward() # type: ignore
                        scalerG.step(optimizerG) # type: ignore
                        scalerG.update() # type: ignore
                    else:
                        errG.backward()
                        optimizerG.step()
                global_step += 1
                if iteration % 5 == 0:
                    if rank == 0:
                        # print('epoch {} iteration{}, G Loss: {}, D Loss: {}'.format(epoch,iteration, errG.item(), errD.item()))
                        log_comet_metrics(experiment, {
                            "G Loss": errG.item(),
                            "D Loss": disc_error.item(),
                            "D-real Loss": errD_real.item(),
                            "D-fake Loss": errD_fake.item(),
                            "Gradient Penalty": grad_penalty if isinstance(grad_penalty, torch.Tensor) else grad_penalty,
                        }, step)
            x_tp2 = x_pos_sample.detach() # type: ignore
            step += 1
        if not args.no_lr_decay and step > 1:
            schedulerG.step()
            schedulerD.step()
        # end of epoch
        if rank == 0:
            if args.save_content:
                if epoch % args.save_content_every == 0:
                    save_log_comet_grid_samples(args, experiment, device, exp_path, netG, pos_coeff, step, real_data) # type: ignore
            if epoch % args.save_ckpt_every == 0:
                if args.use_ema:
                    optimizerG.swap_parameters_with_ema(store_params_in_ema=True) # type: ignore
                torch.save(netG.state_dict(), os.path.join(exp_path, 'netG_{}.pth'.format(epoch)))
                log_comet_models(experiment, netG, exp_path, epoch)
                if args.use_ema:
                    optimizerG.swap_parameters_with_ema(store_params_in_ema=True) # type: ignore

def init_processes(rank, size, fn, args):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = args.master_address
    os.environ['MASTER_PORT'] = '6020'
    torch.cuda.set_device(args.local_rank)
    gpu = args.local_rank
    dist.init_process_group(backend='nccl', init_method='env://', rank=rank, world_size=size)
    fn(rank, gpu, args)
    dist.barrier()
    cleanup()  

def cleanup():
    dist.destroy_process_group()    

if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan parameters')
    parser.add_argument('--seed', type=int, default=1024, help='seed used for initialization')

    parser.add_argument('--resume', action='store_true',default=False)
    
    parser.add_argument('--image_size', type=int, default=64, help='size of image')
    parser.add_argument('--batch_size', type=int, default=2, help='input batch size')
    parser.add_argument('--num_slices_per_direction', type=int, default=32, help='number of slices per direction')
    parser.add_argument('--num_channels', type=int, default=1, help='channel of image')
    parser.add_argument('--centered', action='store_false', default=True, help='-1,1 scale')
    parser.add_argument('--use_geometric', action='store_true',default=False)
    parser.add_argument('--beta_min', type=float, default= 0.1, help='beta_min for diffusion')
    parser.add_argument('--beta_max', type=float, default=20., help='beta_max for diffusion')
    
    parser.add_argument('--use_mixed_precision', action='store_true', default=False, help='use mixed precision training')
    
    parser.add_argument('--num_channels_dae', type=int, default=32, help='number of initial channels in denosing model')
    parser.add_argument('--n_mlp', type=int, default=3, help='number of mlp layers for z')
    parser.add_argument('--ch_mult', nargs='+', type=int, help='channel multiplier', default=[1, 1, 2, 4]) # try 1 2 4 8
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

    parser.add_argument('--embedding_type', type=str, default='positional', choices=['positional', 'fourier'], help='type of time embedding')
    parser.add_argument('--fourier_scale', type=float, default=16., help='scale of fourier transform')
    parser.add_argument('--not_use_tanh', action='store_true', default=False)

    #generator and training
    parser.add_argument('--exp', default='experiment_illite_64', help='name of experiment')
    parser.add_argument('--crops_per_image', type=int, default=100, help='number of crops per image')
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
    parser.add_argument('--num_epoch', type=int, default=500)
    parser.add_argument('--ngf', type=int, default=64)

    parser.add_argument('--lr_g', type=float, default=2e-4, help='learning rate g') # try lr_g == lr_d
    parser.add_argument('--lr_d', type=float, default=1e-4, help='learning rate d')
    parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam')
    parser.add_argument('--beta2', type=float, default=0.9, help='beta2 for adam')
    parser.add_argument('--no_lr_decay', action='store_true', default=False)
    parser.add_argument('--discriminator_update_frequency', type=int, default=5, help='how many iterations to update discriminator')

    parser.add_argument('--use_ema', action='store_true', default=True, help='use EMA or not')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='decay rate for EMA')
    
    parser.add_argument('--r1_gamma', type=float, default=10.0, help='coef for r1 reg') # try 10
    parser.add_argument('--lazy_reg', type=int, default=10, help='lazy regulariation.')

    parser.add_argument('--save_content', action='store_true',default=True)
    parser.add_argument('--save_content_every', type=int, default=10, help='save content for resuming every x epochs')
    parser.add_argument('--save_ckpt_every', type=int, default=10, help='save ckpt every x epochs')

    ###ddp
    parser.add_argument('--num_proc_node', type=int, default=1, help='The number of nodes in multi node env.')
    parser.add_argument('--num_process_per_node', type=int, default=1, help='number of gpus')
    parser.add_argument('--node_rank', type=int, default=0, help='The index of node.')
    parser.add_argument('--local_rank', type=int, default=0, help='rank of process in the node')
    parser.add_argument('--master_address', type=str, default='127.0.0.1', help='address for master')

    args = parser.parse_args()
    args.world_size = args.num_proc_node * args.num_process_per_node
    size = args.num_process_per_node

    if size > 1:
        processes = []
        for rank in range(size):
            args.local_rank = rank
            global_rank = rank + args.node_rank * args.num_process_per_node
            global_size = args.num_proc_node * args.num_process_per_node
            args.global_rank = global_rank
            print('Node rank %d, local proc %d, global proc %d' % (args.node_rank, rank, global_rank))
            p = Process(target=init_processes, args=(global_rank, global_size, train, args))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
    else:
        print('starting in debug mode')
        init_processes(0, size, train, args)
