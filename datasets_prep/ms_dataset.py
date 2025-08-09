import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import random
import numpy as np

import random

import torch
import random
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class SliceDataset(Dataset):
    def __init__(self, image_paths, crop_size=128, crops_per_image=5, device='cuda'):
        """
        Args:
            image_paths (list): list of image file paths (all from one direction)
            crop_size (int): square crop size
            crops_per_image (int): number of random crops per image
            device (str): PyTorch device to store images ('cuda', 'cpu', etc.)
        """
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.device = device
        self.to_tensor = transforms.ToTensor()
        
        # Preload all images into memory on the specified device
        print(f"Preloading {len(image_paths)} images to {device}...")
        self.images = []
        self.valid_crop_bounds = []  # Store valid crop bounds for each image
        
        for i, img_path in enumerate(image_paths):
            try:
                # Load image as RGB
                img = Image.open(img_path).convert('RGB')
                w, h = img.size
                
                if w < self.crop_size or h < self.crop_size:
                    print(f"Warning: Skipping image {img_path} - too small for crop size {self.crop_size}")
                    continue
                
                # Convert to tensor and move to device
                img_tensor = self.to_tensor(img).to(device)
                self.images.append(img_tensor)
                
                # Store valid crop bounds (max top-left coordinates for crops)
                max_top = h - self.crop_size
                max_left = w - self.crop_size
                self.valid_crop_bounds.append((max_top, max_left))
                
            except Exception as e:
                print(f"Warning: Failed to load image {img_path}: {e}")
                continue
        
        print(f"Successfully loaded {len(self.images)} images")
        print(f"Memory usage: {self.get_memory_usage():.2f} MB")
        
        if len(self.images) == 0:
            raise ValueError("No valid images could be loaded")
    
    def __len__(self):
        return len(self.images) * self.crops_per_image
    
    def __getitem__(self, idx):
        img_idx = idx // self.crops_per_image
        
        # Get preloaded image tensor (already on device)
        img = self.images[img_idx]
        max_top, max_left = self.valid_crop_bounds[img_idx]
        
        # Random crop coordinates
        top = random.randint(0, max_top)
        left = random.randint(0, max_left)
        
        # Fast tensor crop (no I/O, already on device)
        cropped_img = img[:, top:top + self.crop_size, left:left + self.crop_size]
        
        # Min-max scale to [-1, 1]
        min_val = cropped_img.amin()
        max_val = cropped_img.amax()
        
        if max_val > min_val:  # normal case
            cropped_img = 2 * (cropped_img - min_val) / (max_val - min_val) - 1
        else:  # flat image — avoid division by zero
            cropped_img = torch.zeros_like(cropped_img)
        # return only one channel
        return cropped_img[0:1, :, :]
    
    def get_memory_usage(self):
        """Returns approximate memory usage in MB"""
        if not self.images:
            return 0
        
        total_elements = sum(img.numel() for img in self.images)
        # Assuming float32 tensors (4 bytes per element)
        memory_mb = (total_elements * 4) / (1024 * 1024)
        return memory_mb

class MSSliceDataset(Dataset):
    """
    Dataset for loading 2D slices from 3D data organized by direction.
    Expects data_paths to be a dict with keys 'x', 'y', 'z', each containing lists of image paths.
    """
    def __init__(self, data_paths, crop_size=128, crops_per_image=5, scale_factor=1.0, 
                 return_range='-11', deterministic=False, seed=42, grayscale=True):
        """
        Args:
            data_paths: dict with keys 'x', 'y', 'z', each containing list of image paths
            crop_size: size of the square crop
            crops_per_image: number of crops to extract per image
            scale_factor: scaling factor for images before cropping
            return_range: '01' for [0,1] range, '-11' for [-1,1] range
            deterministic: if True, uses fixed random crops based on index
            seed: random seed for deterministic mode
        """
        assert return_range in ['01', '-11'], "return_range must be '01' or '-11'"
        assert all(key in data_paths for key in ['x', 'y', 'z']), "data_paths must contain 'x', 'y', 'z' keys"
        
        self.data_paths = data_paths
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.scale_factor = scale_factor
        self.return_range = return_range
        self.deterministic = deterministic
        self.seed = seed
        self.grayscale = grayscale

        # Create a flat list of (path, direction) tuples
        self.all_paths = []
        self.direction_map = {'x': 0, 'y': 1, 'z': 2}
        
        for direction, paths in data_paths.items():
            for path in paths:
                self.all_paths.append((path, self.direction_map[direction]))
        
        # Total number of images across all directions
        self.num_images = len(self.all_paths)
        
        # Base transform without random operations
        self.to_tensor = transforms.ToTensor()
        
        # Store random states for deterministic cropping
        if self.deterministic:
            self._precompute_random_params()
    
    def _precompute_random_params(self):
        """Precompute random parameters for deterministic behavior"""
        rng = np.random.RandomState(self.seed)
        self.crop_params = {}
        self.flip_params = {}
        
        for idx in range(len(self)):
            img_idx = idx // self.crops_per_image
            crop_idx = idx % self.crops_per_image
            
            if img_idx not in self.crop_params:
                self.crop_params[img_idx] = []
                self.flip_params[img_idx] = []
            
            # Store crop parameters and flip decision for each crop
            if crop_idx < len(self.crop_params[img_idx]):
                continue
                
            self.crop_params[img_idx].append({
                'i': rng.rand(),
                'j': rng.rand()
            })
            self.flip_params[img_idx].append(rng.rand() > 0.5)
    
    def __len__(self):
        return self.num_images * self.crops_per_image
    
    def __getitem__(self, idx):
        # Determine which image and which crop
        img_idx = idx // self.crops_per_image
        crop_idx = idx % self.crops_per_image
        
        # Get the image path and direction
        img_path, direction = self.all_paths[img_idx]
        
        # Load and convert image
        img = Image.open(img_path).convert('RGB')
        
        # Apply scaling if needed
        if self.scale_factor != 1.0:
            new_w = int(img.width * self.scale_factor)
            new_h = int(img.height * self.scale_factor)
            img = img.resize((new_w, new_h), Image.BICUBIC)
        
        width, height = img.size
        if width < self.crop_size or height < self.crop_size:
            raise ValueError(f"Image too small for cropping: {img.size} at {img_path}")
        
        # Get crop parameters
        if self.deterministic:
            # Use precomputed parameters
            crop_param = self.crop_params[img_idx][crop_idx]
            i = int(crop_param['i'] * (height - self.crop_size))
            j = int(crop_param['j'] * (width - self.crop_size))
            do_flip = self.flip_params[img_idx][crop_idx]
        else:
            # Random crop
            i, j, h, w = transforms.RandomCrop.get_params(img, output_size=(self.crop_size, self.crop_size))
            do_flip = random.random() > 0.5
        
        # Crop the image
        img = img.crop((j, i, j + self.crop_size, i + self.crop_size))
        
        # Apply horizontal flip
        if do_flip:
            img = transforms.functional.hflip(img)
        
        # Convert to tensor
        img = self.to_tensor(img)
        
        # Adjust range if needed
        if self.return_range == '-11':
            img = 2 * img - 1
        
        # Convert to grayscale if needed
        if self.grayscale:
            img = transforms.functional.rgb_to_grayscale(img, num_output_channels=1)
            
        # Return image and direction label
        return img, direction


class MSSliceDatasetBalanced(Dataset):
    """
    Balanced version that ensures equal sampling from each direction.
    """
    def __init__(self, data_paths, crop_size=128, crops_per_image=5, scale_factor=1.0, 
                 return_range='-11', deterministic=False, seed=42):
        """
        Args:
            data_paths: dict with keys 'x', 'y', 'z', each containing list of image paths
            crop_size: size of the square crop
            crops_per_image: number of crops to extract per image
            scale_factor: scaling factor for images before cropping
            return_range: '01' for [0,1] range, '-11' for [-1,1] range
            deterministic: if True, uses fixed random crops based on index
            seed: random seed for deterministic mode
        """
        assert return_range in ['01', '-11'], "return_range must be '01' or '-11'"
        assert all(key in data_paths for key in ['x', 'y', 'z']), "data_paths must contain 'x', 'y', 'z' keys"
        
        self.data_paths = data_paths
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image
        self.scale_factor = scale_factor
        self.return_range = return_range
        self.deterministic = deterministic
        self.seed = seed
        
        self.direction_map = {'x': 0, 'y': 1, 'z': 2}
        
        # Find the maximum number of images in any direction
        self.max_images_per_direction = max(len(paths) for paths in data_paths.values())
        
        # Total items will be balanced across directions
        self.items_per_direction = self.max_images_per_direction * self.crops_per_image
        
        # Base transform without random operations
        self.to_tensor = transforms.ToTensor()
        
        # Store random states for deterministic cropping
        if self.deterministic:
            self._precompute_random_params()
    
    def _precompute_random_params(self):
        """Precompute random parameters for deterministic behavior"""
        rng = np.random.RandomState(self.seed)
        self.crop_params = {}
        self.flip_params = {}
        
        for direction in ['x', 'y', 'z']:
            self.crop_params[direction] = {}
            self.flip_params[direction] = {}
            
            for img_idx in range(len(self.data_paths[direction])):
                self.crop_params[direction][img_idx] = []
                self.flip_params[direction][img_idx] = []
                
                for crop_idx in range(self.crops_per_image):
                    self.crop_params[direction][img_idx].append({
                        'i': rng.rand(),
                        'j': rng.rand()
                    })
                    self.flip_params[direction][img_idx].append(rng.rand() > 0.5)
    
    def __len__(self):
        # 3 directions * items per direction
        return 3 * self.items_per_direction
    
    def __getitem__(self, idx):
        # Determine direction and index within that direction
        direction_idx = idx // self.items_per_direction
        idx_within_direction = idx % self.items_per_direction
        
        # Get direction name
        direction_name = ['x', 'y', 'z'][direction_idx]
        direction_label = self.direction_map[direction_name]
        
        # Get the list of paths for this direction
        paths = self.data_paths[direction_name]
        num_images = len(paths)
        
        # If we've exhausted real images, cycle back (for balanced sampling)
        img_idx = (idx_within_direction // self.crops_per_image) % num_images
        crop_idx = idx_within_direction % self.crops_per_image
        
        # Get the image path
        img_path = paths[img_idx]
        
        # Load and convert image
        img = Image.open(img_path).convert('RGB')
        
        # Apply scaling if needed
        if self.scale_factor != 1.0:
            new_w = int(img.width * self.scale_factor)
            new_h = int(img.height * self.scale_factor)
            img = img.resize((new_w, new_h), Image.BICUBIC)
        
        width, height = img.size
        if width < self.crop_size or height < self.crop_size:
            raise ValueError(f"Image too small for cropping: {img.size} at {img_path}")
        
        # Get crop parameters
        if self.deterministic:
            # Use precomputed parameters
            crop_param = self.crop_params[direction_name][img_idx][crop_idx]
            i = int(crop_param['i'] * (height - self.crop_size))
            j = int(crop_param['j'] * (width - self.crop_size))
            do_flip = self.flip_params[direction_name][img_idx][crop_idx]
        else:
            # Random crop
            i, j, h, w = transforms.RandomCrop.get_params(img, output_size=(self.crop_size, self.crop_size))
            do_flip = random.random() > 0.5
        
        # Crop the image
        img = img.crop((j, i, j + self.crop_size, i + self.crop_size))
        
        # Apply horizontal flip
        if do_flip:
            img = transforms.functional.hflip(img)
        
        # Convert to tensor
        img = self.to_tensor(img)
        
        # Adjust range if needed
        if self.return_range == '-11':
            img = 2 * img - 1
        
        # Return image and direction label
        return img, direction_label

