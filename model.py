"""
Deep Learning model architecture for PD-MCI classification.

This module implements the FCNClassifier with optional Feature Enhancement Module.
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEnhancementModule(nn.Module):
    """
    Feature Enhancement Module with ROI projection, spatial attention, and channel attention.
    
    Fusion rule: enhanced = features * roi_mask * spatial_attn * channel_attn
    """
    
    def __init__(self, in_channels: int = 128, reduction: int = 16):
        """
        Args:
            in_channels: Number of input channels (default: 128)
            reduction: Reduction ratio for channel attention MLP (default: 16)
        """
        super(FeatureEnhancementModule, self).__init__()
        self.in_channels = in_channels
        
        # Spatial Attention
        # Channel-wise pooling: (B, C, H, W) -> (B, 1, H, W)
        self.spatial_pool = nn.AdaptiveAvgPool2d((None, None))  # Keep spatial dims
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        
        # Channel Attention
        # Global average pooling: (B, C, H, W) -> (B, C, 1, 1)
        self.channel_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, roi_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features of shape (B, C, H, W) where C=128, H=90, W=5
            roi_mask: ROI mask of shape (B, 1, H, 1) where H=90
            
        Returns:
            Enhanced features of same shape as input
        """
        # ROI Projection: Apply mask
        # roi_mask: (B, 1, 90, 1) - already broadcastable
        x_roi = x * roi_mask
        
        # Spatial Attention
        # Channel-wise mean pooling: (B, 128, 90, 5) -> (B, 1, 90, 5)
        spatial_attn = torch.mean(x_roi, dim=1, keepdim=True)  # (B, 1, 90, 5)
        spatial_attn = self.spatial_conv(spatial_attn)  # (B, 1, 90, 5)
        
        # Channel Attention
        # Global average pooling: (B, 128, 90, 5) -> (B, 128, 1, 1)
        channel_attn = self.channel_pool(x_roi)  # (B, 128, 1, 1)
        channel_attn = channel_attn.squeeze(-1).squeeze(-1)  # (B, 128)
        channel_attn = self.channel_mlp(channel_attn)  # (B, 128)
        channel_attn = channel_attn.unsqueeze(-1).unsqueeze(-1)  # (B, 128, 1, 1)
        
        # Fusion: Element-wise multiplication
        # enhanced = features * roi_mask * spatial_attn * channel_attn
        enhanced = x_roi * spatial_attn * channel_attn
        
        return enhanced


class FCNClassifier(nn.Module):
    """
    Fully Convolutional Network for PD-MCI classification.
    
    Architecture:
    - Encoder: 90x90 -> 90x45 -> 90x15 -> 90x5 (Bottleneck)
    - Enhancement Module (optional): ROI projection + Spatial/Channel Attention
    - Decoder: 90x5 -> 90x15 -> 90x45 -> 90x90
    - Classification Head: Flatten -> MLP -> 2 classes
    """
    
    def __init__(
        self,
        use_enhancement: bool = False,
        roi_mask: Optional[np.ndarray] = None
    ):
        """
        Args:
            use_enhancement: Whether to use Feature Enhancement Module
            roi_mask: Binary ROI mask of shape (90,) for enhancement module
        """
        super(FCNClassifier, self).__init__()
        self.use_enhancement = use_enhancement
        
        # Encoder
        # Block 1: (B, 1, 90, 90) -> (B, 32, 90, 45)
        self.encoder1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Block 2: (B, 32, 90, 45) -> (B, 64, 90, 15)
        self.encoder2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 3), stride=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Block 3 (Bottleneck): (B, 64, 90, 15) -> (B, 128, 90, 5)
        self.encoder3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 3), stride=(1, 3), padding=(0, 1), bias=False),
            nn.ReLU(inplace=True)
        )
        
        # Enhancement Module
        if use_enhancement:
            if roi_mask is None:
                raise ValueError("roi_mask must be provided when use_enhancement=True")
            
            # Convert ROI mask to tensor and register as buffer
            if isinstance(roi_mask, np.ndarray):
                roi_mask = torch.from_numpy(roi_mask).float()
            
            # Expand mask to (1, 1, 90, 1) for broadcasting
            # Will be expanded to (B, 1, 90, 1) in forward
            self.register_buffer('roi_mask', roi_mask.view(1, 1, 90, 1))
            self.enhancement = FeatureEnhancementModule(in_channels=128, reduction=16)
        else:
            self.register_buffer('roi_mask', None)
        
        # Decoder
        # Block 1: (B, 128, 90, 5) -> (B, 64, 90, 15)
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=(1, 3), stride=(1, 3), padding=(0, 0), output_padding=(0, 0), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Block 2: (B, 64, 90, 15) -> (B, 32, 90, 45)
        self.decoder2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=(1, 3), stride=(1, 3), padding=(0, 0), output_padding=(0, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Block 3: (B, 32, 90, 45) -> (B, 1, 90, 90)
        self.decoder3 = nn.Sequential(
            nn.ConvTranspose2d(32, 1, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1), output_padding=(0, 0), bias=False),
            nn.ReLU(inplace=True)
        )
        
        # Classification Head
        # Flatten: (B, 1, 90, 90) -> (B, 8100)
        # MLP: 8100 -> 512 -> 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8100, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 1, 90, 90)
            
        Returns:
            Logits of shape (B, 2)
        """
        # Encoder
        # (B, 1, 90, 90) -> (B, 32, 90, 45)
        x = self.encoder1(x)
        
        # (B, 32, 90, 45) -> (B, 64, 90, 15)
        x = self.encoder2(x)
        
        # (B, 64, 90, 15) -> (B, 128, 90, 5)
        x = self.encoder3(x)
        
        # Enhancement Module (if enabled)
        if self.use_enhancement:
            # Expand ROI mask to batch size: (1, 1, 90, 1) -> (B, 1, 90, 1)
            batch_size = x.size(0)
            roi_mask = self.roi_mask.expand(batch_size, -1, -1, -1)
            
            # Apply enhancement: (B, 128, 90, 5) -> (B, 128, 90, 5)
            x = self.enhancement(x, roi_mask)
        
        # Decoder
        # (B, 128, 90, 5) -> (B, 64, 90, 15)
        x = self.decoder1(x)
        
        # (B, 64, 90, 15) -> (B, 32, 90, 45)
        x = self.decoder2(x)
        
        # (B, 32, 90, 45) -> (B, 1, 90, 90)
        x = self.decoder3(x)
        
        # Classification Head
        # (B, 1, 90, 90) -> (B, 8100) -> (B, 512) -> (B, 2)
        logits = self.classifier(x)
        
        return logits

