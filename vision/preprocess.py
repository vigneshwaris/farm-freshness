'''Implements deterministic spatial resizing to model input dimensions (H_m, W_m).  Performs channel-wise normalization with standard ImageNet or custom RGB mean/standard deviations.  Supports training-time data augmentations (rotations, scaling, color jitters) while keeping test-time transformations strictly deterministic. ''' 
"""
preprocess.py
Image preprocessing and augmentation routines for food freshness assessment.
"""

import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image


# Default normalisation parameters (standard ImageNet statistics)
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]
DEFAULT_INPUT_SIZE = (224, 224)


def get_transforms(img_size=DEFAULT_INPUT_SIZE, is_training=False):
    """
    Constructs torchvision transform pipeline.
    
    Args:
        img_size (tuple): Target spatial dimensions (Height, Width).
        is_training (bool): If True, applies random training augmentations.
    
    Returns:
        torchvision.transforms.Compose: Composed transformation pipeline.
    """
    if is_training:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD)
        ])


def preprocess_numpy_image(image_bgr, img_size=DEFAULT_INPUT_SIZE, mean=DEFAULT_MEAN, std=DEFAULT_STD):
    """
    Deterministic preprocessing for a single OpenCV/NumPy BGR image.
    
    Args:
        image_bgr (np.ndarray): Input image in BGR format (H, W, 3).
        img_size (tuple): Target spatial dimensions (Height, Width).
        mean (list): Channel-wise normalisation means [R, G, B].
        std (list): Channel-wise normalisation standard deviations [R, G, B].
        
    Returns:
        torch.Tensor: Preprocessed tensor of shape (1, 3, H, W).
    """
    # 1. Convert BGR to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    # 2. Resize to network dimensions
    image_resized = cv2.resize(image_rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_LINEAR)
    
    # 3. Scale pixel intensities [0, 1]
    image_float = image_resized.astype(np.float32) / 255.0
    
    # 4. Channel-wise normalisation
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    image_norm = (image_float - mean) / std
    
    # 5. Convert (H, W, C) -> (C, H, W) and add batch dimension -> (1, C, H, W)
    tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0).float()
    
    return tensor