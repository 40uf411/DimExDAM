# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This file has been modified from a file in the Score SDE library
# which was released under the Apache License.
#
# Source:
# https://github.com/yang-song/score_sde_pytorch/blob/main/models/layerspp.py
#
# The license for the original version of this file can be
# found in this directory (LICENSE_Apache). The modifications
# to this file are subject to the same Apache License.
# ---------------------------------------------------------------

# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: skip-file
''' Codes adapted from https://github.com/yang-song/score_sde_pytorch/blob/main/models/ncsnpp.py
'''

from . import utils, layers, layerspp, dense_layer
import torch.nn as nn
import functools
import torch
import numpy as np


ResnetBlockDDPM = layerspp.ResnetBlockDDPMpp_Adagn3D
ResnetBlockBigGAN = layerspp.ResnetBlockBigGANpp_Adagn3D
ResnetBlockBigGAN_one = layerspp.ResnetBlockBigGANpp_Adagn_one3D

Combine3D = layerspp.Combine3D
conv3x3x3 = layerspp.conv3x3x3
conv1x1x1 = layerspp.conv1x1x1
get_act = layers.get_act
default_initializer = layers.default_init
dense = dense_layer.dense

class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        return input / torch.sqrt(torch.mean(input ** 2, dim=1, keepdim=True) + 1e-8)


@utils.register_model(name='ncsnpp')
class NCSNpp(nn.Module):
  """NCSN++ model"""

  def _maybe_checkpoint(self, fn, *args):
      if self.use_checkpoint:
          import torch.utils.checkpoint as checkpoint
          return checkpoint.checkpoint(fn, *args, use_reentrant=False)
      else:
          return fn(*args)

  def __init__(self, config, use_checkpoint=True):
    super().__init__()
    self.config = config
    self.not_use_tanh = config.not_use_tanh
    self.act = act = nn.SiLU()
    self.z_emb_dim = z_emb_dim = config.z_emb_dim
    self.use_checkpoint = use_checkpoint
    
    self.nf = nf = config.num_channels_dae
    ch_mult = config.ch_mult
    self.num_res_blocks = num_res_blocks = config.num_res_blocks
    self.attn_resolutions = attn_resolutions = config.attn_resolutions
    dropout = config.dropout
    resamp_with_conv = config.resamp_with_conv
    self.num_resolutions = num_resolutions = len(ch_mult)
    self.all_resolutions = all_resolutions = [config.image_size // (2 ** i) for i in range(num_resolutions)]

    self.conditional = conditional = config.conditional  # noise-conditional
    fir = config.fir
    fir_kernel = config.fir_kernel
    self.skip_rescale = skip_rescale = config.skip_rescale
    self.resblock_type = resblock_type = config.resblock_type.lower()
    self.progressive = progressive = config.progressive.lower()
    self.progressive_input = progressive_input = config.progressive_input.lower()
    self.embedding_type = embedding_type = config.embedding_type.lower()
    init_scale = 0.
    assert progressive in ['none', 'output_skip', 'residual']
    assert progressive_input in ['none', 'input_skip', 'residual']
    assert embedding_type in ['fourier', 'positional']
    combine_method = config.progressive_combine.lower()
    combiner = functools.partial(Combine3D, method=combine_method)

    modules = []
    # timestep/noise_level embedding; only for continuous training
    if embedding_type == 'fourier':
      # Gaussian Fourier features embeddings.
      #assert config.training.continuous, "Fourier features are only used for continuous training."

      modules.append(layerspp.GaussianFourierProjection(
        embedding_size=nf, scale=config.fourier_scale
      ))
      embed_dim = 2 * nf

    elif embedding_type == 'positional':
      embed_dim = nf

    else:
      raise ValueError(f'embedding type {embedding_type} unknown.')

    if conditional:
      modules.append(nn.Linear(embed_dim, nf * 4))
      modules[-1].weight.data = default_initializer()(modules[-1].weight.shape)
      nn.init.zeros_(modules[-1].bias)
      modules.append(nn.Linear(nf * 4, nf * 4))
      modules[-1].weight.data = default_initializer()(modules[-1].weight.shape)
      nn.init.zeros_(modules[-1].bias)

    AttnBlock = functools.partial(layers.MultiHeadAttnBlock3D,
                                  init_scale=init_scale,
                                  skip_rescale=skip_rescale)

    Upsample = functools.partial(layerspp.Upsample3D,
                                 with_conv=resamp_with_conv, fir=fir, fir_kernel=fir_kernel)

    if progressive == 'output_skip':
      self.pyramid_upsample = layerspp.Upsample3D(fir=fir, fir_kernel=fir_kernel, with_conv=False)
    elif progressive == 'residual':
      pyramid_upsample = functools.partial(layerspp.Upsample3D,
                                           fir=fir, fir_kernel=fir_kernel, with_conv=True)

    Downsample = functools.partial(layerspp.Downsample3D,
                                   with_conv=resamp_with_conv, fir=fir, fir_kernel=fir_kernel)

    if progressive_input == 'input_skip':
      self.pyramid_downsample = layerspp.Downsample3D(fir=fir, fir_kernel=fir_kernel, with_conv=False)
    elif progressive_input == 'residual':
      pyramid_downsample = functools.partial(layerspp.Downsample3D,
                                             fir=fir, fir_kernel=fir_kernel, with_conv=True)

    if resblock_type == 'ddpm':
      ResnetBlock = functools.partial(ResnetBlockDDPM,
                                      act=act,
                                      dropout=dropout,
                                      init_scale=init_scale,
                                      skip_rescale=skip_rescale,
                                      temb_dim=nf * 4,
                                      zemb_dim = z_emb_dim)

    elif resblock_type == 'biggan':
      ResnetBlock = functools.partial(ResnetBlockBigGAN,
                                      act=act,
                                      dropout=dropout,
                                      fir=fir,
                                      fir_kernel=fir_kernel,
                                      init_scale=init_scale,
                                      skip_rescale=skip_rescale,
                                      temb_dim=nf * 4,
                                      zemb_dim = z_emb_dim)
    elif resblock_type == 'biggan_oneadagn':
      ResnetBlock = functools.partial(ResnetBlockBigGAN_one,
                                      act=act,
                                      dropout=dropout,
                                      fir=fir,
                                      fir_kernel=fir_kernel,
                                      init_scale=init_scale,
                                      skip_rescale=skip_rescale,
                                      temb_dim=nf * 4,
                                      zemb_dim = z_emb_dim)

    else:
      raise ValueError(f'resblock type {resblock_type} unrecognized.')

    # Downsampling block

    channels = config.num_channels
    if progressive_input != 'none':
      input_pyramid_ch = channels

    modules.append(conv3x3x3(channels, nf))
    hs_c = [nf]

    in_ch = nf
    for i_level in range(num_resolutions):
      # Residual blocks for this resolution
      for i_block in range(num_res_blocks):
        out_ch = nf * ch_mult[i_level]
        modules.append(ResnetBlock(in_ch=in_ch, out_ch=out_ch))
        in_ch = out_ch

        if all_resolutions[i_level] in attn_resolutions:
          modules.append(AttnBlock(channels=in_ch))
        hs_c.append(in_ch)

      if i_level != num_resolutions - 1:
        if resblock_type == 'ddpm':
          modules.append(Downsample(in_ch=in_ch))
        else:
          modules.append(ResnetBlock(down=True, in_ch=in_ch))

        if progressive_input == 'input_skip':
          modules.append(combiner(dim1=input_pyramid_ch, dim2=in_ch))
          if combine_method == 'cat':
            in_ch *= 2

        elif progressive_input == 'residual':
          modules.append(pyramid_downsample(in_ch=input_pyramid_ch, out_ch=in_ch))
          input_pyramid_ch = in_ch

        hs_c.append(in_ch)

    in_ch = hs_c[-1]
    modules.append(ResnetBlock(in_ch=in_ch))
    modules.append(AttnBlock(channels=in_ch))
    modules.append(ResnetBlock(in_ch=in_ch))

    pyramid_ch = 0
    # Upsampling block
    for i_level in reversed(range(num_resolutions)):
      for i_block in range(num_res_blocks + 1):
        out_ch = nf * ch_mult[i_level]
        modules.append(ResnetBlock(in_ch=in_ch + hs_c.pop(),
                                   out_ch=out_ch))
        in_ch = out_ch

      if all_resolutions[i_level] in attn_resolutions:
        modules.append(AttnBlock(channels=in_ch))

      if progressive != 'none':
        if i_level == num_resolutions - 1:
          if progressive == 'output_skip':
            modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                        num_channels=in_ch, eps=1e-6))
            modules.append(conv3x3x3(in_ch, channels, init_scale=init_scale))
            pyramid_ch = channels
          elif progressive == 'residual':
            modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                        num_channels=in_ch, eps=1e-6))
            modules.append(conv3x3x3(in_ch, in_ch, bias=True))
            pyramid_ch = in_ch
          else:
            raise ValueError(f'{progressive} is not a valid name.')
        else:
          if progressive == 'output_skip':
            modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                        num_channels=in_ch, eps=1e-6))
            modules.append(conv3x3x3(in_ch, channels, bias=True, init_scale=init_scale))
            pyramid_ch = channels
          elif progressive == 'residual':
            modules.append(pyramid_upsample(in_ch=pyramid_ch, out_ch=in_ch))
            pyramid_ch = in_ch
          else:
            raise ValueError(f'{progressive} is not a valid name')

      if i_level != 0:
        if resblock_type == 'ddpm':
          modules.append(Upsample(in_ch=in_ch))
        else:
          modules.append(ResnetBlock(in_ch=in_ch, up=True))

    assert not hs_c

    if progressive != 'output_skip':
      modules.append(nn.GroupNorm(num_groups=min(in_ch // 4, 32),
                                  num_channels=in_ch, eps=1e-6))
      modules.append(conv3x3x3(in_ch, channels, init_scale=init_scale))

    self.all_modules = nn.ModuleList(modules)
    
    
    mapping_layers = [PixelNorm(),
                      dense(config.nz, z_emb_dim),
                      self.act,]
    for _ in range(config.n_mlp):
        mapping_layers.append(dense(z_emb_dim, z_emb_dim))
        mapping_layers.append(self.act)
    self.z_transform = nn.Sequential(*mapping_layers)
    
  def forward(self, x, time_cond, z):
    # timestep/noise_level embedding; only for continuous training
    zemb = self.z_transform(z)
    modules = self.all_modules
    m_idx = 0
    if self.embedding_type == 'fourier':
      # Gaussian Fourier features embeddings.
      used_sigmas = time_cond
      temb = modules[m_idx](torch.log(used_sigmas))
      m_idx += 1

    elif self.embedding_type == 'positional':
      # Sinusoidal positional embeddings.
      timesteps = time_cond
     
      temb = layers.get_timestep_embedding(timesteps, self.nf)

    else:
      raise ValueError(f'embedding type {self.embedding_type} unknown.')

    if self.conditional:
      temb = modules[m_idx](temb)
      m_idx += 1
      temb = modules[m_idx](self.act(temb))
      m_idx += 1
    else:
      temb = None

    if not self.config.centered:
      # If input data is in [0, 1]
      x = 2 * x - 1.

    # Downsampling block
    input_pyramid = None
    if self.progressive_input != 'none':
      input_pyramid = x

    hs = [modules[m_idx](x)]
    m_idx += 1
    for i_level in range(self.num_resolutions):
      # Residual blocks for this resolution
      for i_block in range(self.num_res_blocks):
        # h = modules[m_idx](hs[-1], temb, zemb)
        h = self._maybe_checkpoint(modules[m_idx], hs[-1], temb, zemb)
        m_idx += 1
        if h.shape[-1] in self.attn_resolutions:
          #h = modules[m_idx](h)
          h = self._maybe_checkpoint(modules[m_idx], h)
          m_idx += 1

        hs.append(h)

      if i_level != self.num_resolutions - 1:
        if self.resblock_type == 'ddpm':
          # h = modules[m_idx](hs[-1])
          h = self._maybe_checkpoint(modules[m_idx], hs[-1])
          m_idx += 1
        else:
          # h = modules[m_idx](hs[-1], temb, zemb)
          h = self._maybe_checkpoint(modules[m_idx], hs[-1], temb, zemb)
          m_idx += 1

        if self.progressive_input == 'input_skip':
          # input_pyramid = self.pyramid_downsample(input_pyramid)
          input_pyramid = self._maybe_checkpoint(self.pyramid_downsample, input_pyramid)
          # h = modules[m_idx](input_pyramid, h)
          h = self._maybe_checkpoint(modules[m_idx], input_pyramid, h)
          m_idx += 1

        elif self.progressive_input == 'residual':
          # input_pyramid = modules[m_idx](input_pyramid)
          input_pyramid = self._maybe_checkpoint(modules[m_idx], input_pyramid)
          m_idx += 1
          if self.skip_rescale:
            input_pyramid = (input_pyramid + h) / np.sqrt(2.)
          else:
            input_pyramid = input_pyramid + h
          h = input_pyramid
        hs.append(h)

    h = hs[-1]
    # h = modules[m_idx](h, temb, zemb)
    h = self._maybe_checkpoint(modules[m_idx], h, temb, zemb)
    m_idx += 1
    # h = modules[m_idx](h)
    h = self._maybe_checkpoint(modules[m_idx], h)
    m_idx += 1
    # h = modules[m_idx](h, temb, zemb)
    h = self._maybe_checkpoint(modules[m_idx], h, temb, zemb)
    m_idx += 1

    pyramid = None

    # Upsampling block
    for i_level in reversed(range(self.num_resolutions)):
      for i_block in range(self.num_res_blocks + 1):
        # h = modules[m_idx](torch.cat([h, hs.pop()], dim=1), temb, zemb)
        h = self._maybe_checkpoint(modules[m_idx], torch.cat([h, hs.pop()], dim=1), temb, zemb)
        m_idx += 1

      if h.shape[-1] in self.attn_resolutions:
        # h = modules[m_idx](h)
        h = self._maybe_checkpoint(modules[m_idx], h)
        m_idx += 1

      if self.progressive != 'none':
        if i_level == self.num_resolutions - 1:
          if self.progressive == 'output_skip':
            # pyramid = self.act(modules[m_idx](h))
            pyramid = self._maybe_checkpoint(self.act, modules[m_idx](h))
            m_idx += 1
            pyramid = modules[m_idx](pyramid)
            m_idx += 1
          elif self.progressive == 'residual':
            # pyramid = self.act(modules[m_idx](h))
            pyramid = self._maybe_checkpoint(self.act, modules[m_idx](h))
            m_idx += 1
            # pyramid = modules[m_idx](pyramid)
            pyramid = self._maybe_checkpoint(modules[m_idx], pyramid)
            m_idx += 1
          else:
            raise ValueError(f'{self.progressive} is not a valid name.')
        else:
          if self.progressive == 'output_skip':
            # pyramid = self.pyramid_upsample(pyramid)
            pyramid = self._maybe_checkpoint(self.pyramid_upsample, pyramid)
            # pyramid_h = self.act(modules[m_idx](h))
            pyramid_h = self._maybe_checkpoint(self.act, modules[m_idx](h))
            m_idx += 1
            # pyramid_h = modules[m_idx](pyramid_h)
            pyramid_h = self._maybe_checkpoint(modules[m_idx], pyramid_h)
            m_idx += 1
            pyramid = pyramid + pyramid_h
          elif self.progressive == 'residual':
            # pyramid = modules[m_idx](pyramid)
            pyramid = self._maybe_checkpoint(modules[m_idx], pyramid)
            m_idx += 1
            if self.skip_rescale:
              pyramid = (pyramid + h) / np.sqrt(2.)
            else:
              pyramid = pyramid + h
            h = pyramid
          else:
            raise ValueError(f'{self.progressive} is not a valid name')

      if i_level != 0:
        if self.resblock_type == 'ddpm':
          # h = modules[m_idx](h)
          h = self._maybe_checkpoint(modules[m_idx], h)
          m_idx += 1
        else:
          # h = modules[m_idx](h, temb, zemb)
          h = self._maybe_checkpoint(modules[m_idx], h, temb, zemb)
          m_idx += 1

    assert not hs

    if self.progressive == 'output_skip':
      h = pyramid
    else:
      h = self.act(modules[m_idx](h))
      m_idx += 1
      # h = modules[m_idx](h)
      h = self._maybe_checkpoint(modules[m_idx], h)
      m_idx += 1

    assert m_idx == len(modules)
    
    if not self.not_use_tanh:

        return torch.tanh(h)
    else:
        return h


if __name__ == "__main__":
    import time
    import torch
    import torch.nn as nn
    from torchview import draw_graph

    def count_parameters(model: nn.Module):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def model_size_bytes(num_params: int, dtype=torch.float32):
        return num_params * torch.tensor([], dtype=dtype).element_size()

    def measure_forward_backward(model, x, time_cond, z, loss_fn=torch.nn.MSELoss()):
        timings = {}
        model.zero_grad()
        t0 = time.perf_counter()
        y = model(x, time_cond, z)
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

    params = {
        'not_use_tanh':      False,
        'z_emb_dim':         256,
        'num_channels_dae':  128,
        'ch_mult':           [1, 1, 2, 2, 4, 4],
        'num_res_blocks':    2,
        'attn_resolutions':  (16,),
        'dropout':           0.0,
        'resamp_with_conv':  True,
        'conditional':       True,
        'fir':               True,
        'fir_kernel':        [1, 3, 3, 1],
        'skip_rescale':      True,
        'resblock_type':     'biggan',
        'progressive':       'none',
        'progressive_input': 'residual',
        'progressive_combine':'sum',
        'embedding_type':    'positional',
        'fourier_scale':     16.0,
        'image_size':        64,
        'num_channels':      1,
        'nz':                100,
        'n_mlp':             3,
        'centered':          True
    }

    class Config:
        def __init__(self, d):
            for k, v in d.items():
                setattr(self, k, v)

    config = Config(params)
    model = NCSNpp(config).to(device)
    model.eval()

    batch_size = 2
    # Dummy inputs: x (B, C, D, H, W), time_cond (B,), z (B, nz)
    x         = torch.randn(batch_size,
                             params['num_channels'],
                             params['image_size'],
                             params['image_size'],
                             params['image_size'],
                             device=device)
    time_cond = torch.randn(batch_size, device=device)
    z         = torch.randn(batch_size, params['nz'], device=device)

    # Save architecture diagram
    try:
      graph = draw_graph(
        model,
        input_size=[tuple(x.shape),
                    tuple(time_cond.shape),
                    tuple(z.shape)],
        expand_nested=True
      )
      graph.visual_graph.savefig("generator_arch.png")
      print("🔍 Architecture diagram saved as generator_arch.png")
    except Exception as e:
      print(f"⚠️ Skipped architecture diagram: {e}")

    # Warm up
    with torch.no_grad():
        _ = model(x, time_cond, z)

    # Measure timings
    timings = measure_forward_backward(model, x, time_cond, z)

    # Summarize
    total_params    = count_parameters(model)
    total_size_mb   = model_size_bytes(total_params) / (1024**2)
    print("\n===== Model Summary =====")
    print(f" Device:             {device}")
    print(f" Batch size:         {batch_size}")
    print(f" Input shapes:       x={x.shape}, time_cond={time_cond.shape}, z={z.shape}")
    print(f" # parameters:       {total_params:,}")
    print(f" Model size (MB):    {total_size_mb:.2f}")
    print(f" Forward pass time:  {timings['forward_s']*1000:.1f} ms")
    print(f" Backward pass time: {timings['backward_s']*1000:.1f} ms")
    print("=========================\n")