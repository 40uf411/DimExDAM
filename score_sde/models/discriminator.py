# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import numpy as np
from . import up_or_down_sampling
from . import dense_layer
from . import layers

dense = dense_layer.dense
conv2d = dense_layer.conv2d
get_sinusoidal_positional_embedding = layers.get_timestep_embedding

def maybe_sn(module: nn.Module, use_sn: bool) -> nn.Module:
    """Apply spectral normalization to Conv2d and Linear layers if use_sn is True."""
    if not use_sn:
        return module
    for name, layer in module.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            try:
                setattr(module, name.split('.')[-1], nn.utils.spectral_norm(layer))
            except Exception:
                pass
    return module

class TimestepEmbedding(nn.Module):
    def __init__(
        self, embedding_dim=128, hidden_dim=128, output_dim=128, act=nn.LeakyReLU(0.2), use_sn=False
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.main = nn.Sequential(
            dense(embedding_dim, hidden_dim),
            act,
            dense(hidden_dim, output_dim),
        )
        # Apply spectral normalization if requested
        self.main = maybe_sn(self.main, use_sn)

    def forward(self, temp):
        dev  = next(self.main.parameters()).device
        dt   = next(self.main.parameters()).dtype
        temb = get_sinusoidal_positional_embedding(temp, self.embedding_dim)
        temb = temb.to(device=dev, dtype=dt)
        temb = self.main(temb)
        return temb

class PlaneEmbedding(nn.Module):
    def __init__(
        self,
        num_planes=3,
        embedding_dim=128,
        hidden_dim=128,
        output_dim=128,
        act=nn.LeakyReLU(0.2),
        use_sn=False,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(num_planes, embedding_dim)
        self.main = nn.Sequential(
            dense(embedding_dim, hidden_dim),
            act,
            dense(hidden_dim, output_dim),
        )
        # Apply spectral normalization if requested
        self.main = maybe_sn(self.main, use_sn)

    def forward(self, plane_idx):
        dev  = self.embedding.weight.device
        dt   = self.embedding.weight.dtype
        plane_idx = plane_idx.to(dev)
        p_emb = self.embedding(plane_idx).to(dtype=dt)
        p_emb = self.main(p_emb)
        return p_emb

class DownConvBlock(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        kernel_size=3,
        padding=1,
        t_emb_dim=128,
        downsample=False,
        act=nn.LeakyReLU(0.2),
        fir_kernel=(1, 3, 3, 1),
        use_sn=False,
    ):
        super().__init__()
        self.fir_kernel = fir_kernel
        self.downsample = downsample
        
        self.conv1 = nn.Sequential(
            conv2d(in_channel, out_channel, kernel_size, padding=padding),
        )
        self.conv2 = nn.Sequential(
            conv2d(
                out_channel, out_channel, kernel_size, padding=padding, init_scale=0.0
            )
        )
        self.dense_t1 = dense(t_emb_dim, out_channel)
        self.skip = nn.Sequential(
            conv2d(in_channel, out_channel, 1, padding=0, bias=False),
        )
        
        # Apply spectral normalization if requested
        self.conv1 = maybe_sn(self.conv1, use_sn)
        self.conv2 = maybe_sn(self.conv2, use_sn)
        self.dense_t1 = maybe_sn(self.dense_t1, use_sn)
        self.skip = maybe_sn(self.skip, use_sn)
        
        self.act = act

    def forward(self, input, t_emb):
        dev = next(self.dense_t1.parameters()).device
        dt  = next(self.dense_t1.parameters()).dtype
        t_emb = t_emb.to(device=dev, dtype=dt)
        out = self.act(input)
        out = self.conv1(out)
        out += self.dense_t1(t_emb)[..., None, None]
        out = self.act(out)
        if self.downsample:
            out = up_or_down_sampling.downsample_2d(out, self.fir_kernel, factor=2)
            input = up_or_down_sampling.downsample_2d(input, self.fir_kernel, factor=2)
        out = self.conv2(out)
        skip = self.skip(input)
        out = (out + skip) / np.sqrt(2)
        return out

class Discriminator_small(nn.Module):
    """A time-dependent discriminator for small images (CIFAR10, StackMNIST)."""
    def __init__(self, nc=3, ngf=64, t_emb_dim=128, act=nn.LeakyReLU(0.2), use_sn_D=False):
        super().__init__()
        # Gaussian random feature embedding layer for time
        self.act = act
        self.use_sn_D = use_sn_D
        
        self.t_embed = TimestepEmbedding(
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
            use_sn=use_sn_D,
        )
        self.p_embed = PlaneEmbedding(
            num_planes=3,
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
            use_sn=use_sn_D,
        )
        self.embed_fusion = nn.Sequential(
            dense(t_emb_dim * 2, t_emb_dim * 2),
            self.act,
            dense(t_emb_dim * 2, t_emb_dim * 2),
        )
        self.embed_fusion = maybe_sn(self.embed_fusion, use_sn_D)

        # Encoding layers where the resolution decreases
        self.start_conv = conv2d(nc*2, ngf * 2, 1, padding=0)
        self.start_conv = maybe_sn(self.start_conv, use_sn_D)
        
        self.conv1 = DownConvBlock(ngf * 2, ngf * 2, t_emb_dim=t_emb_dim * 2, act=act, use_sn=use_sn_D)
        self.conv2 = DownConvBlock(
            ngf * 2, ngf * 4, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv3 = DownConvBlock(
            ngf * 4, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv4 = DownConvBlock(
            ngf * 8, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        
        self.final_conv = conv2d(ngf * 8 + 1, ngf * 8, 3, padding=1, init_scale=0.0)
        self.final_conv = maybe_sn(self.final_conv, use_sn_D)
        
        self.end_linear = dense(ngf * 8, 1)
        self.end_linear = maybe_sn(self.end_linear, use_sn_D)
        
        self.stddev_group = 4
        self.stddev_feat = 1

    def forward(self, x, t, p, x_t):
        t_embed = self.act(self.t_embed(t))
        p_embed = self.act(self.p_embed(p))
        all_embedded = self.embed_fusion(torch.cat((t_embed, p_embed), dim=-1))

        input_x = torch.cat((x, x_t), dim=1)
        h0 = self.start_conv(input_x)
        h1 = self.conv1(h0, all_embedded)
        h2 = self.conv2(h1, all_embedded)
        h3 = self.conv3(h2, all_embedded)
        out = self.conv4(h3, all_embedded)

        batch, channel, height, width = out.shape
        group = min(batch, self.stddev_group)
        stddev = out.view(
            group, -1, self.stddev_feat, channel // self.stddev_feat, height, width
        )
        stddev = torch.sqrt(stddev.var(0, unbiased=False) + 1e-8)
        stddev = stddev.mean([2, 3, 4], keepdims=True).squeeze(2)  # type: ignore
        stddev = stddev.repeat(group, 1, height, width)
        out = torch.cat([out, stddev], 1)

        out = self.final_conv(out)
        out = self.act(out)
        out = out.view(out.shape[0], out.shape[1], -1).sum(2)
        out = self.end_linear(out)

        return out

class Discriminator_large(nn.Module):
    """A time-dependent discriminator for large images (CelebA, LSUN)."""
    def __init__(self, nc=1, ngf=32, t_emb_dim=128, act=nn.LeakyReLU(0.2), use_sn_D=False):
        super().__init__()
        # Gaussian random feature embedding layer for time
        self.act = act
        self.use_sn_D = use_sn_D
        
        self.t_embed = TimestepEmbedding(
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
            use_sn=use_sn_D,
        )
        self.p_embed = PlaneEmbedding(
            num_planes=3,
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
            use_sn=use_sn_D,
        )
        self.embed_fusion = nn.Sequential(
            dense(t_emb_dim * 2, t_emb_dim * 2),
            self.act,
            dense(t_emb_dim * 2, t_emb_dim * 2),
        )
        self.embed_fusion = maybe_sn(self.embed_fusion, use_sn_D)

        self.start_conv = conv2d(nc*2, ngf * 2, 1, padding=0)
        self.start_conv = maybe_sn(self.start_conv, use_sn_D)
        
        self.conv1 = DownConvBlock(
            ngf * 2, ngf * 4, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv2 = DownConvBlock(
            ngf * 4, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv3 = DownConvBlock(
            ngf * 8, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv4 = DownConvBlock(
            ngf * 8, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv5 = DownConvBlock(
            ngf * 8, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        self.conv6 = DownConvBlock(
            ngf * 8, ngf * 8, t_emb_dim=t_emb_dim * 2, downsample=True, act=act, use_sn=use_sn_D
        )
        
        self.final_conv = conv2d(ngf * 8 + 1, ngf * 8, 3, padding=1)
        self.final_conv = maybe_sn(self.final_conv, use_sn_D)
        
        self.end_linear = dense(ngf * 8, 1)
        self.end_linear = maybe_sn(self.end_linear, use_sn_D)
        
        self.stddev_group = 4
        self.stddev_feat = 1

    def forward(self, x, t, p, x_t):
        # print(x.shape, t.shape, p.shape, x_t.shape)
        t_embed = self.act(self.t_embed(t))
        p_embed = self.act(self.p_embed(p))
        all_embedded = self.embed_fusion(torch.cat((t_embed, p_embed), dim=-1))

        input_x = torch.cat((x, x_t), dim=1)
        h = self.start_conv(input_x)
        h = self.conv1(h, all_embedded)
        h = self.conv2(h, all_embedded)
        h = self.conv3(h, all_embedded)
        h = self.conv4(h, all_embedded)
        h = self.conv5(h, all_embedded)
        out = self.conv6(h, all_embedded)

        batch, channel, height, width = out.shape
        group = min(batch, self.stddev_group)
        stddev = out.view(
            group, -1, self.stddev_feat, channel // self.stddev_feat, height, width
        )
        stddev = torch.sqrt(stddev.var(0, unbiased=False) + 1e-8)
        stddev = stddev.mean([2, 3, 4], keepdims=True).squeeze(2)  # type: ignore
        stddev = stddev.repeat(group, 1, height, width)
        out = torch.cat([out, stddev], 1)

        out = self.final_conv(out)
        out = self.act(out)
        out = out.view(out.shape[0], out.shape[1], -1).sum(2)
        out = self.end_linear(out)

        return out

if __name__ == "__main__":
    import time
    import torch
    import torch.nn as nn
    from torchview import draw_graph

    def count_parameters(model: nn.Module):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def model_size_bytes(num_params: int, dtype=torch.float32):
        return num_params * torch.tensor([], dtype=dtype).element_size()

    def measure_forward_backward(model, x, time_cond, plane_cond, x_t, loss_fn=torch.nn.MSELoss()):
        timings = {}
        model.zero_grad()
        t0 = time.perf_counter()
        y = model(x, time_cond, plane_cond, x_t)
        if x.is_cuda: torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss = loss_fn(y, torch.zeros_like(y))
        loss.backward()
        if x.is_cuda: torch.cuda.synchronize()
        t2 = time.perf_counter()
        timings['forward_s'] = t1 - t0
        timings['backward_s'] = t2 - t1
        return timings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config for discriminator
    batch_size = 2
    image_size = 64
    nc = 1  # Number of channels
    t_emb_dim = 128  # Time embedding dim
    num_planes = 3  # 'XY', 'XZ', 'YZ'

    # Test both with and without spectral normalization
    for use_sn_D in [False, True]:
        print(f"\n{'='*50}")
        print(f"Testing with use_sn_D = {use_sn_D}")
        print(f"{'='*50}")
        
        # Instantiate discriminator
        model = Discriminator_large(
            nc=nc,
            ngf=64,
            t_emb_dim=t_emb_dim,
            act=nn.LeakyReLU(0.2),
            use_sn_D=use_sn_D
        ).to(device)
        model.eval()

        # Dummy inputs
        x = torch.randn(batch_size, nc, image_size, image_size, device=device)
        x_t = torch.randn_like(x)
        time_cond = torch.randn(batch_size, device=device)
        plane_cond = torch.randint(0, num_planes, (batch_size,), device=device)

        # Warm up
        with torch.no_grad():
            _ = model(x, time_cond, plane_cond, x_t)

        # Measure timings
        timings = measure_forward_backward(model, x, time_cond, plane_cond, x_t)

        # Summarize
        total_params = count_parameters(model)
        total_size_mb = model_size_bytes(total_params) / (1024**2)
        print(f" Device: {device}")
        print(f" Batch size: {batch_size}")
        print(f" Input shapes: x={x.shape}, time={time_cond.shape}, plane={plane_cond.shape}, x_t={x_t.shape}")
        print(f" # parameters: {total_params:,}")
        print(f" Model size (MB): {total_size_mb:.2f}")
        print(f" Forward pass time: {timings['forward_s']*1000:.1f} ms")
        print(f" Backward pass time: {timings['backward_s']*1000:.1f} ms")
        print(f" Spectral norm enabled: {use_sn_D}")