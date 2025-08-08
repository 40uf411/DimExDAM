# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This file has been modified from a file in the Score SDE library
# which was released under the Apache License.
#
# Source:
# https://github.com/yang-song/score_sde_pytorch/blob/main/models/utils.py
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

import torch
import numpy as np

_MODELS = {}

def register_model(cls=None, *, name=None):
  """A decorator for registering model classes."""

  def _register(cls):
    if name is None:
      local_name = cls.__name__
    else:
      local_name = name
    if local_name in _MODELS:
      raise ValueError(f'Already registered model with name: {local_name}')
    _MODELS[local_name] = cls
    return cls

  if cls is None:
    return _register
  else:
    return _register(cls)

def get_model(name):
  return _MODELS[name]

def get_sigmas(config):
  """Get sigmas --- the set of noise levels for SMLD from config files.
  Args:
    config: A ConfigDict object parsed from the config file
  Returns:
    sigmas: a jax numpy arrary of noise levels
  """
  sigmas = np.exp(
    np.linspace(np.log(config.model.sigma_max), np.log(config.model.sigma_min), config.model.num_scales))

  return sigmas

def get_ddpm_params(config):
  """Get betas and alphas --- parameters used in the original DDPM paper."""
  num_diffusion_timesteps = 1000
  # parameters need to be adapted if number of time steps differs from 1000
  beta_start = config.model.beta_min / config.model.num_scales
  beta_end = config.model.beta_max / config.model.num_scales
  betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)

  alphas = 1. - betas
  alphas_cumprod = np.cumprod(alphas, axis=0)
  sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
  sqrt_1m_alphas_cumprod = np.sqrt(1. - alphas_cumprod)

  return {
    'betas': betas,
    'alphas': alphas,
    'alphas_cumprod': alphas_cumprod,
    'sqrt_alphas_cumprod': sqrt_alphas_cumprod,
    'sqrt_1m_alphas_cumprod': sqrt_1m_alphas_cumprod,
    'beta_min': beta_start * (num_diffusion_timesteps - 1),
    'beta_max': beta_end * (num_diffusion_timesteps - 1),
    'num_diffusion_timesteps': num_diffusion_timesteps
  }

def create_model(config):
  """Create the score model."""
  model_name = config.model.name
  score_model = get_model(model_name)(config)
  score_model = score_model.to(config.device)
  score_model = torch.nn.DataParallel(score_model)
  return score_model

def get_model_fn(model, train=False):
  """Create a function to give the output of the score-based model.

  Args:
    model: The score model.
    train: `True` for training and `False` for evaluation.

  Returns:
    A model function.
  """

  def model_fn(x, labels):
    """Compute the output of the score-based model.

    Args:
      x: A mini-batch of input data.
      labels: A mini-batch of conditioning variables for time steps. Should be interpreted differently
        for different models.

    Returns:
      A tuple of (model output, new mutable states)
    """
    if not train:
      model.eval()
      return model(x, labels)
    else:
      model.train()
      return model(x, labels)

  return model_fn

def to_flattened_numpy(x):
  """Flatten a torch tensor `x` and convert it to numpy."""
  return x.detach().cpu().numpy().reshape((-1,))

def from_flattened_numpy(x, shape):
  """Form a torch tensor with the given `shape` from a flattened numpy array `x`."""
  return torch.from_numpy(x.reshape(shape))

def extract_slices_from_3d(x_3d_1, x_3d_2, num_slices_per_direction=None, shuffle=True):
    """
    Extract 2D slices from two 3D data blocks along all three directions using the same indices.
    
    Args:
        x_3d_1: torch.Tensor of shape (batch_size, channels, depth, height, width) - first block
        x_3d_2: torch.Tensor of shape (batch_size, channels, depth, height, width) - second block
        num_slices_per_direction: int or None. If specified, randomly sample this many slices
                                 from each direction. If None, extract all slices.
        shuffle: bool. Whether to shuffle the slices and labels together.
    
    Returns:
        slices_1: torch.Tensor of shape (total_slices, channels, H, W) from first block
        slices_2: torch.Tensor of shape (total_slices, channels, H, W) from second block
        labels: torch.Tensor of shape (total_slices,) with values 0, 1, or 2
                representing x, y, z directions respectively
    """
    # Ensure both inputs have the same shape
    assert x_3d_1.shape == x_3d_2.shape, "Both 3D blocks must have the same shape"
    
    batch_size, channels, D, H, W = x_3d_1.shape
    
    all_slices_1 = []
    all_slices_2 = []
    all_labels = []
    
    # Extract slices along each direction
    for batch_idx in range(batch_size):
        # Direction 0 (x-axis): slices of shape (channels, H, W)
        if num_slices_per_direction is None:
            indices_x = list(range(D))
        else:
            # Generate random indices once and use for both blocks
            indices_x = torch.randperm(D)[:min(num_slices_per_direction, D)].tolist()
        
        for i in indices_x:
            slice_x_1 = x_3d_1[batch_idx, :, i, :, :]  # (channels, H, W)
            slice_x_2 = x_3d_2[batch_idx, :, i, :, :]  # (channels, H, W)
            all_slices_1.append(slice_x_1)
            all_slices_2.append(slice_x_2)
            all_labels.append(0)
        
        # Direction 1 (y-axis): slices of shape (channels, D, W)
        if num_slices_per_direction is None:
            indices_y = list(range(H))
        else:
            # Generate random indices once and use for both blocks
            indices_y = torch.randperm(H)[:min(num_slices_per_direction, H)].tolist()
        
        for i in indices_y:
            slice_y_1 = x_3d_1[batch_idx, :, :, i, :]  # (channels, D, W)
            slice_y_2 = x_3d_2[batch_idx, :, :, i, :]  # (channels, D, W)
            all_slices_1.append(slice_y_1)
            all_slices_2.append(slice_y_2)
            all_labels.append(1)
        
        # Direction 2 (z-axis): slices of shape (channels, D, H)
        if num_slices_per_direction is None:
            indices_z = list(range(W))
        else:
            # Generate random indices once and use for both blocks
            indices_z = torch.randperm(W)[:min(num_slices_per_direction, W)].tolist()
        
        for i in indices_z:
            slice_z_1 = x_3d_1[batch_idx, :, :, :, i]  # (channels, D, H)
            slice_z_2 = x_3d_2[batch_idx, :, :, :, i]  # (channels, D, H)
            all_slices_1.append(slice_z_1)
            all_slices_2.append(slice_z_2)
            all_labels.append(2)
    
    # Stack all slices and labels
    slices_1 = torch.stack(all_slices_1)
    slices_2 = torch.stack(all_slices_2)
    labels = torch.tensor(all_labels, dtype=torch.long, device=x_3d_1.device)
    
    # Shuffle if requested - apply same permutation to all three tensors
    if shuffle:
        num_slices = slices_1.shape[0]
        perm = torch.randperm(num_slices)
        slices_1 = slices_1[perm]
        slices_2 = slices_2[perm]
        labels = labels[perm]
    
    return slices_1, slices_2, labels

def extract_plane_slices(volume_3d, plane, num_slices=None, indices=None):
   """
   Extract 2D slices from 3D volume for a specific plane
  
   Args:
       volume_3d: Tensor of shape [batch, channels, depth, height, width]
       plane: 'xy', 'xz', or 'yz'
       num_slices: Number of slices to extract (if None, use all slices)
       indices: Optional list of indices to extract slices from (if None, random indices will be used)
  
   Returns:
       2D slices tensor of shape [num_slices, channels, H, W]
   """
   batch_size = volume_3d.shape[0]
   depth = volume_3d.shape[2]  # Extract depth from volume_3d dimensions
   
   if indices is None:
       if num_slices is None:
           raise ValueError("num_slices must be specified if indices is None")
       indices = torch.randint(0, depth, (num_slices,), device=volume_3d.device)
   
   # Randomly select samples for each slice
   sample_indices = torch.randint(0, batch_size, (num_slices,), device=volume_3d.device) # type : ignore
   
   if plane == 'x':
       # Extract axial slices (along depth dimension)
       if num_slices is None:
           # Return all slices
           slices = volume_3d.permute(0, 2, 1, 3, 4).contiguous()  # [B, D, C, H, W]
           total_slices = slices.shape[0] * slices.shape[1]  # B*D
           return slices.view(-1, *slices.shape[2:]), torch.zeros(total_slices, dtype=torch.long, device=volume_3d.device)  # [B*D, C, H, W]
       else:
           slices = []
           for i in range(num_slices):
               sample_idx = sample_indices[i]
               slice_idx = indices[i]
               slices.append(volume_3d[sample_idx:sample_idx+1, :, slice_idx, :, :])  # [1, C, H, W]
           return torch.cat(slices, dim=0), torch.zeros(num_slices, dtype=torch.long, device=volume_3d.device)  # [num_slices, C, H, W]
  
   elif plane == 'y':
       # Extract coronal slices (along height dimension)
       if num_slices is None:
           slices = volume_3d.permute(0, 3, 1, 2, 4).contiguous()  # [B, H, C, D, W]
           total_slices = slices.shape[0] * slices.shape[1]  # B*H
           return slices.view(-1, *slices.shape[2:]), torch.ones(total_slices, dtype=torch.long, device=volume_3d.device)  # [B*H, C, D, W]
       else:
           slices = []
           for i in range(num_slices):
               sample_idx = sample_indices[i]
               slice_idx = indices[i]
               slices.append(volume_3d[sample_idx:sample_idx+1, :, :, slice_idx, :])  # [1, C, D, W]
           return torch.cat(slices, dim=0), torch.ones(num_slices, dtype=torch.long, device=volume_3d.device)  # [num_slices, C, D, W]
           
   elif plane == 'z':
       # Extract sagittal slices (along width dimension)
       if num_slices is None:
           slices = volume_3d.permute(0, 4, 1, 2, 3).contiguous()  # [B, W, C, D, H]
           total_slices = slices.shape[0] * slices.shape[1]  # B*W
           return slices.view(-1, *slices.shape[2:]), 2 * torch.ones(total_slices, dtype=torch.long, device=volume_3d.device)  # [B*W, C, D, H]
       else:
           slices = []
           for i in range(num_slices):
               sample_idx = sample_indices[i]
               slice_idx = indices[i]
               slices.append(volume_3d[sample_idx:sample_idx+1, :, :, :, slice_idx])  # [1, C, D, H]
           return torch.cat(slices, dim=0), 2 * torch.ones(num_slices, dtype=torch.long, device=volume_3d.device)  # [num_slices, C, D, H]
   else:
       raise ValueError(f"Unknown plane: {plane}")

def extract_plane_slices_controlled(volume_3d, plane, slice_indices_matrix=None, slices_per_sample=None, sampling_strategy='random'):
    """
    Extracts 2D slices from a 3D cubic volume with controlled sampling.
    
    Args:
        volume_3d (torch.Tensor): Tensor of shape [B, C, D, H, W] where D=H=W (cubic).
        plane (str): The plane to slice: 'x' (axial), 'y' (coronal), or 'z' (sagittal).
        slice_indices_matrix (torch.Tensor, optional): 2D tensor of shape [B, N] where each row 
            contains the slice indices for that batch sample. Takes precedence over slices_per_sample.
        slices_per_sample (int, optional): Number of slices to extract per sample. 
            Required if slice_indices_matrix is None.
        sampling_strategy (str): Sampling strategy when using slices_per_sample: 'random', 'uniform', or 'stratified'.
    
    Returns:
        tuple[torch.Tensor, torch.Tensor]:
        - slices: 4D tensor of shape [B*N, C, H, W] containing extracted 2D slices
        - labels: 1D tensor of shape [B*N] with plane labels (0='x', 1='y', 2='z')
        
    Example:
        # Extract specific slices
        indices = torch.tensor([[0, 5, 10], [2, 7, 12]])  # 2 samples, 3 slices each
        slices, labels = extract_plane_slices_controlled(volume, 'x', slice_indices_matrix=indices)
        # Output: slices.shape = [6, C, H, W], labels.shape = [6]
        
        # Extract random slices
        slices, labels = extract_plane_slices_controlled(volume, 'x', slices_per_sample=16)
        # Output: slices.shape = [B*16, C, H, W], labels.shape = [B*16]
    """
    b, c, d, h, w = volume_3d.shape
    
    # Map plane to dimension info (simplified for cubic volumes)
    plane_config = {
        'x': {'label': 0, 'max_size': d},  # slice along depth
        'y': {'label': 1, 'max_size': h},  # slice along height
        'z': {'label': 2, 'max_size': w}   # slice along width
    }
    
    if plane not in plane_config:
        raise ValueError(f"Unknown plane: '{plane}'. Must be one of {list(plane_config.keys())}.")
    
    config = plane_config[plane]
    label = config['label']
    max_size = config['max_size']
    
    # Handle input parameters
    if slice_indices_matrix is not None:
        if slice_indices_matrix.dim() != 2:
            raise ValueError("slice_indices_matrix must be a 2D tensor")
        if slice_indices_matrix.shape[0] != b:
            raise ValueError(f"slice_indices_matrix first dimension must match batch size {b}")
        
        indices_matrix = slice_indices_matrix
        n_slices = indices_matrix.shape[1]
        
        # Validate indices are within bounds
        if torch.any(indices_matrix >= max_size) or torch.any(indices_matrix < 0):
            raise ValueError(f"Slice indices must be in range [0, {max_size})")
            
    elif slices_per_sample is not None:
        n_slices = slices_per_sample
        # Use helper function to generate indices with specified strategy
        indices_matrix = create_balanced_slice_indices(b, n_slices, max_size, volume_3d.device, sampling_strategy)
    else:
        raise ValueError("Either slice_indices_matrix or slices_per_sample must be provided")
    
    # Create batch indices for advanced indexing
    batch_indices = torch.arange(b, device=volume_3d.device).unsqueeze(1).expand(b, n_slices)
    
    # Flatten for vectorized extraction
    flat_batch_indices = batch_indices.flatten()  # [B*N]
    flat_slice_indices = indices_matrix.flatten()  # [B*N]
    
    # Extract slices using advanced indexing - maintains gradients
    if plane == 'x':
        extracted_slices = volume_3d[flat_batch_indices, :, flat_slice_indices, :, :]
    elif plane == 'y':
        extracted_slices = volume_3d[flat_batch_indices, :, :, flat_slice_indices, :]
    else:  # plane == 'z'
        extracted_slices = volume_3d[flat_batch_indices, :, :, :, flat_slice_indices]
    
    # Create labels
    total_slices = b * n_slices
    labels = torch.full((total_slices,), label, dtype=torch.long, device=volume_3d.device)
    
    return extracted_slices, labels

def create_balanced_slice_indices(batch_size, slices_per_sample, max_slice_idx, device=None, strategy='random'):
    """
    Helper function to create slice indices matrix with different sampling strategies.
    
    Args:
        batch_size (int): Number of samples in batch
        slices_per_sample (int): Number of slices per sample
        max_slice_idx (int): Maximum valid slice index
        device: PyTorch device
        strategy (str): 'random', 'uniform', 'stratified'
        
    Returns:
        torch.Tensor: Indices matrix of shape [batch_size, slices_per_sample]
    """
    if device is None:
        device = torch.device('cpu')
    
    if strategy == 'random':
        return torch.randint(0, max_slice_idx, (batch_size, slices_per_sample), device=device)
    
    elif strategy == 'uniform':
        # Evenly spaced slices
        base_indices = torch.linspace(0, max_slice_idx-1, slices_per_sample, device=device).long()
        return base_indices.unsqueeze(0).expand(batch_size, -1)
    
    elif strategy == 'stratified':
        if slices_per_sample > max_slice_idx:
            # Fallback to random if more slices requested than available
            return torch.randint(0, max_slice_idx, (batch_size, slices_per_sample), device=device)
        
        # Simplified stratified approach - fully vectorized
        stratum_size = max_slice_idx / slices_per_sample
        base_positions = torch.arange(slices_per_sample, device=device, dtype=torch.float32) * stratum_size
        
        # Add random offset within each stratum for each batch sample
        random_offsets = torch.rand(batch_size, slices_per_sample, device=device) * stratum_size
        indices = (base_positions.unsqueeze(0) + random_offsets).long()
        
        # Ensure indices are within valid range
        return torch.clamp(indices, max=max_slice_idx - 1)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

def create_random_3d_noise(batch_size, channels, depth, height, width, device):
    """
    Creates random 3D noise of the specified dimensions.
    
    Args:
        batch_size: Batch size
        channels: Number of channels
        depth: Depth dimension
        height: Height dimension
        width: Width dimension
        device: Device to create tensor on
        
    Returns:
        Tensor of random noise with shape [batch_size, channels, depth, height, width]
    """
    return torch.randn(batch_size, channels, depth, height, width, device=device)
