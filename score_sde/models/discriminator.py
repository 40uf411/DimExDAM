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


class TimestepEmbedding(nn.Module):
    def __init__(
        self, embedding_dim=128, hidden_dim=128, output_dim=128, act=nn.LeakyReLU(0.2)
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

    def forward(self, temp):
        temb = get_sinusoidal_positional_embedding(temp, self.embedding_dim)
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

    def forward(self, plane_idx):
        p_emb = self.embedding(plane_idx)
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
        self.act = act
        self.skip = nn.Sequential(
            conv2d(in_channel, out_channel, 1, padding=0, bias=False),
        )

    def forward(self, input, t_emb):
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

    def __init__(self, nc=1, ngf=64, t_emb_dim=128, act=nn.LeakyReLU(0.2), use_sn_D=True, use_checkpoint=True, predict_plane=False):
        super().__init__()
        # Gaussian random feature embedding layer for time
        self.use_checkpoint = use_checkpoint
        self.act = act
        self.predict_plane = predict_plane
        self.t_embed = TimestepEmbedding(
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
        )
        if not self.predict_plane:
            t_emb_dim = t_emb_dim * 2
            self.p_embed = PlaneEmbedding(
                num_planes=3,
                embedding_dim=t_emb_dim,
                hidden_dim=t_emb_dim,
                output_dim=t_emb_dim,
                act=act,
            )
            self.embed_fusion = nn.Sequential(
                dense(t_emb_dim, t_emb_dim * 2),
                self.act,
                dense(t_emb_dim, t_emb_dim * 2),
            )

        # Encoding layers where the resolution decreases
        self.start_conv = conv2d(nc*2, ngf * 2, 1, padding=0)
        self.conv1 = DownConvBlock(ngf * 2, ngf * 2, t_emb_dim=t_emb_dim, act=act)
        self.conv2 = DownConvBlock(ngf * 2, ngf * 4, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv3 = DownConvBlock(ngf * 4, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv4 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)

        self.final_conv = conv2d(ngf * 8 + 1, ngf * 8, 3, padding=1, init_scale=0.0)
        self.end_linear = dense(ngf * 8, 1)
        if predict_plane:
            self.end_linear_predict = dense(ngf * 8, 3)

        self.stddev_group = 4
        self.stddev_feat = 1
        # Apply Spectral Norm if enabled
        if use_sn_D:
            self.apply(self._apply_spectral_norm)

    def _apply_spectral_norm(self, module):
        """Recursively apply spectral norm to all Conv2d / Linear layers."""
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.utils.spectral_norm(module)

    def _maybe_checkpoint(self, fn, *args):
        if self.use_checkpoint:
            import torch.utils.checkpoint as checkpoint
            return checkpoint.checkpoint(fn, *args, use_reentrant=False)
        else:
            return fn(*args)

    def forward(self, x, t, p, x_t):
        t_embed = self.act(self.t_embed(t))
        
        if not self.predict_plane:
            p_embed = self.act(self.p_embed(p))
            all_embedded = self.embed_fusion(torch.cat((t_embed, p_embed), dim=-1))
        else:
            all_embedded = t_embed
        
        input_x = torch.cat((x, x_t), dim=1)
        h0 = self._maybe_checkpoint(self.start_conv, input_x)
        h1 = self._maybe_checkpoint(self.conv1, h0, all_embedded)
        h2 = self._maybe_checkpoint(self.conv2, h1, all_embedded)
        h3 = self._maybe_checkpoint(self.conv3, h2, all_embedded)
        out = self._maybe_checkpoint(self.conv4, h3, all_embedded)

        batch, channel, height, width = out.shape
        group = min(batch, self.stddev_group)
        
        print(f"all_embedded.size(): {all_embedded.size()}")
        print(f"x.size(): {x.size()}")
        print(f"out.size(): {out.size()}")
        print(f"group: {group}")
        print(f"stddev_feat: {self.stddev_feat}")
        print(f"channel: {channel}")
        print(f"height: {height}")
        print(f"width: {width}")

        stddev = out.view(group, -1, self.stddev_feat, channel // self.stddev_feat, height, width)
        stddev = torch.sqrt(stddev.var(0, unbiased=False) + 1e-8)
        stddev = stddev.mean([2, 3, 4], keepdims=True).squeeze(2)  # type: ignore
        stddev = stddev.repeat(group, 1, height, width)
        out = torch.cat([out, stddev], 1)
        out = self.final_conv(out)
        out = self.act(out)
        out = out.view(out.shape[0], out.shape[1], -1).sum(2)
        out = self.end_linear(out)
        return self.end_linear(out), self.end_linear_predict(out) if self.predict_plane else self.end_linear(out), torch.tensor(0)


class Discriminator_medium(nn.Module):
    """A time-dependent discriminator for medium images."""

    def __init__(self, nc=1, ngf=64, t_emb_dim=128, act=nn.LeakyReLU(0.2), use_sn_D=True, use_checkpoint=True, predict_plane=False):
        super().__init__()
        # Gaussian random feature embedding layer for time
        self.use_checkpoint = use_checkpoint
        self.act = act
        self.predict_plane = predict_plane
        self.t_embed = TimestepEmbedding(
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
        )
        if not self.predict_plane:
            t_emb_dim = t_emb_dim * 2
            self.p_embed = PlaneEmbedding(
                num_planes=3,
                embedding_dim=t_emb_dim,
                hidden_dim=t_emb_dim,
                output_dim=t_emb_dim,
                act=act,
            )
            self.embed_fusion = nn.Sequential(
                dense(t_emb_dim, t_emb_dim * 2),
                self.act,
                dense(t_emb_dim, t_emb_dim * 2),
            )

        # Encoding layers where the resolution decreases
        self.start_conv = conv2d(nc*2, ngf * 2, 1, padding=0)
        self.conv1 = DownConvBlock(ngf * 2, ngf * 2, t_emb_dim=t_emb_dim, act=act)
        self.conv2 = DownConvBlock(ngf * 2, ngf * 4, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv3 = DownConvBlock(ngf * 4, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv4 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv5 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)

        self.final_conv = conv2d(ngf * 8 + 1, ngf * 8, 3, padding=1, init_scale=0.0)
        self.end_linear = dense(ngf * 8, 1)
        if predict_plane:
            self.end_linear_predict = dense(ngf * 8, 3)

        self.stddev_group = 4
        self.stddev_feat = 1
        # Apply Spectral Norm if enabled
        if use_sn_D:
            self.apply(self._apply_spectral_norm)

    def _apply_spectral_norm(self, module):
        """Recursively apply spectral norm to all Conv2d / Linear layers."""
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.utils.spectral_norm(module)

    def _maybe_checkpoint(self, fn, *args):
        if self.use_checkpoint:
            import torch.utils.checkpoint as checkpoint
            return checkpoint.checkpoint(fn, *args, use_reentrant=False)
        else:
            return fn(*args)

    def forward(self, x, t, p, x_t):
        t_embed = self.act(self.t_embed(t))
        
        if self.predict_plane:
            p_embed = self.act(self.p_embed(p))
            all_embedded = self.embed_fusion(torch.cat((t_embed, p_embed), dim=-1))
        else:
            all_embedded = t_embed
        
        input_x = torch.cat((x, x_t), dim=1)
        h0 = self._maybe_checkpoint(self.start_conv, input_x)
        h1 = self._maybe_checkpoint(self.conv1, h0, all_embedded)
        h2 = self._maybe_checkpoint(self.conv2, h1, all_embedded)
        h3 = self._maybe_checkpoint(self.conv3, h2, all_embedded)
        h4 = self._maybe_checkpoint(self.conv4, h3, all_embedded)
        out = self._maybe_checkpoint(self.conv5, h4, all_embedded)

        batch, channel, height, width = out.shape
        group = min(batch, self.stddev_group)
        stddev = out.view(group, -1, self.stddev_feat, channel // self.stddev_feat, height, width)
        stddev = torch.sqrt(stddev.var(0, unbiased=False) + 1e-8)
        stddev = stddev.mean([2, 3, 4], keepdims=True).squeeze(2)  # type: ignore
        stddev = stddev.repeat(group, 1, height, width)
        out = torch.cat([out, stddev], 1)
        out = self.final_conv(out)
        out = self.act(out)
        out = out.view(out.shape[0], out.shape[1], -1).sum(2)
        out = self.end_linear(out)
        return self.end_linear(out), self.end_linear_predict(out) if self.predict_plane else self.end_linear(out), torch.tensor(0)

class Discriminator_large(nn.Module):
    """A time-dependent discriminator for large images (CelebA, LSUN)."""

    def __init__(self, nc=1, ngf=32, t_emb_dim=128, act=nn.LeakyReLU(0.2), use_sn_D=True, use_checkpoint=True, predict_plane=False):
        super().__init__()
        # Gaussian random feature embedding layer for time
        self.use_checkpoint = use_checkpoint
        self.act = act
        self.predict_plane = predict_plane
        self.t_embed = TimestepEmbedding(
            embedding_dim=t_emb_dim,
            hidden_dim=t_emb_dim,
            output_dim=t_emb_dim,
            act=act,
        )
        if not self.predict_plane:
            t_emb_dim = t_emb_dim * 2
            self.p_embed = PlaneEmbedding(
                num_planes=3,
                embedding_dim=t_emb_dim,
                hidden_dim=t_emb_dim,
                output_dim=t_emb_dim,
                act=act,
            )
            self.embed_fusion = nn.Sequential(
                dense(t_emb_dim, t_emb_dim * 2),
                self.act,
                dense(t_emb_dim, t_emb_dim * 2),
            )

        self.start_conv = conv2d(nc*2, ngf * 2, 1, padding=0)
        self.conv1 = DownConvBlock(ngf * 2, ngf * 4, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv2 = DownConvBlock(ngf * 4, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv3 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv4 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv5 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.conv6 = DownConvBlock(ngf * 8, ngf * 8, t_emb_dim=t_emb_dim, downsample=True, act=act)
        self.final_conv = conv2d(ngf * 8 + 1, ngf * 8, 3, padding=1)
        self.end_linear = dense(ngf * 8, 1)
        if self.predict_plane:
            self.end_linear_predict = dense(ngf * 8, 3)
        self.stddev_group = 4
        self.stddev_feat = 1

        # Apply Spectral Norm if enabled
        if use_sn_D:
            self.apply(self._apply_spectral_norm)

    def _apply_spectral_norm(self, module):
        """Recursively apply spectral norm to all Conv2d / Linear layers."""
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.utils.spectral_norm(module)


    def _maybe_checkpoint(self, fn, *args):
        if self.use_checkpoint:
            import torch.utils.checkpoint as checkpoint
            return checkpoint.checkpoint(fn, *args, use_reentrant=False)
        else:
            return fn(*args)


    def forward(self, x, t, p, x_t):
        # print(x.shape, t.shape, p.shape, x_t.shape)
        t_embed = self.act(self.t_embed(t))
        if not self.predict_plane:
            p_embed = self.act(self.p_embed(p))
            all_embedded = self.embed_fusion(torch.cat((t_embed, p_embed), dim=-1))
        else:
            all_embedded = t_embed

        input_x = torch.cat((x, x_t), dim=1)
        h = self._maybe_checkpoint(self.start_conv, input_x)
        h = self._maybe_checkpoint(self.conv1, h, all_embedded)
        h = self._maybe_checkpoint(self.conv2, h, all_embedded)
        h = self._maybe_checkpoint(self.conv3, h, all_embedded)
        h = self._maybe_checkpoint(self.conv4, h, all_embedded)
        h = self._maybe_checkpoint(self.conv5, h, all_embedded)
        out = self._maybe_checkpoint(self.conv6, h, all_embedded)

        batch, channel, height, width = out.shape
        group = min(batch, self.stddev_group)
        stddev = out.view(group, -1, self.stddev_feat, channel // self.stddev_feat, height, width)
        stddev = torch.sqrt(stddev.var(0, unbiased=False) + 1e-8)
        stddev = stddev.mean([2, 3, 4], keepdims=True).squeeze(2)  # type: ignore
        stddev = stddev.repeat(group, 1, height, width)
        out = torch.cat([out, stddev], 1)
        out = self.final_conv(out)
        out = self.act(out)
        out = out.view(out.shape[0], out.shape[1], -1).sum(2)
        return self.end_linear(out), self.end_linear_predict(out) if self.predict_plane else self.end_linear(out), torch.tensor(0)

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

        timings['forward_s']  = t1 - t0
        timings['backward_s'] = t2 - t1
        return timings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config for discriminator
    batch_size = 2
    image_size = 64
    nc         = 1      # Number of channels
    t_emb_dim  = 128    # Time embedding dim
    num_planes = 3      # 'XY', 'XZ', 'YZ'

    # Instantiate discriminator
    model = Discriminator_large(
        nc=nc,
        ngf=64,
        t_emb_dim=t_emb_dim,
        act=nn.LeakyReLU(0.2)
    ).to(device)
    model.eval()

    # Dummy inputs
    x         = torch.randn(batch_size, nc, image_size, image_size, device=device)
    x_t       = torch.randn_like(x)
    time_cond = torch.randn(batch_size, device=device)
    plane_cond = torch.randint(0, num_planes, (batch_size,), device=device)

    # Save architecture diagram
    try:
        graph = draw_graph(
            model,
            input_size=[tuple(x.shape),
                        tuple(time_cond.shape),
                        tuple(plane_cond.shape),
                        tuple(x_t.shape)],
            expand_nested=True
        )
        graph.visual_graph.savefig("discriminator_arch.png")
        print("🔍 Architecture diagram saved as discriminator_arch.png")
    except Exception as e:
        print(f"⚠️ Skipped architecture diagram: {e}")

    # Warm up
    with torch.no_grad():
        _ = model(x, time_cond, plane_cond, x_t)

    # Measure timings
    timings = measure_forward_backward(model, x, time_cond, plane_cond, x_t)

    # Summarize
    total_params  = count_parameters(model)
    total_size_mb = model_size_bytes(total_params) / (1024**2)

    print("\n===== Model Summary =====")
    print(f" Device:             {device}")
    print(f" Batch size:         {batch_size}")
    print(f" Input shapes:       x={x.shape}, time={time_cond.shape}, plane={plane_cond.shape}, x_t={x_t.shape}")
    print(f" # parameters:       {total_params:,}")
    print(f" Model size (MB):    {total_size_mb:.2f}")
    print(f" Forward pass time:  {timings['forward_s']*1000:.1f} ms")
    print(f" Backward pass time: {timings['backward_s']*1000:.1f} ms")
    print("=========================\n")
