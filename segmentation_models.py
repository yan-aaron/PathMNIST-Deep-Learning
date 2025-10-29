import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPSegmentation(nn.Module):
    """
    Simple MLP model for segmentation.
    Flattens input, applies multiple linear layers, reshapes to output mask.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super(MLPSegmentation, self).__init__()
        # PathMNIST images are 3x28x28 = 2352 input features
        # Output should be 1x28x28 = 784 features
        self.fc1 = nn.Linear(in_channels * 28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, out_channels * 28 * 28)
        self.dropout = nn.Dropout(0.2)
        self.out_channels = out_channels
        
    def forward(self, x):
        batch_size = x.size(0)
        # Flatten input
        x = x.view(batch_size, -1)
        
        # MLP layers with ReLU and dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        
        # Reshape to segmentation mask
        x = x.view(batch_size, self.out_channels, 28, 28)
        x = torch.sigmoid(x)
        
        return x

class SimpleCNN(nn.Module):
    """
    Simple CNN for segmentation with encoder-decoder architecture.
    No skip connections (unlike U-Net).
    """
    def __init__(self, in_channels=3, out_channels=1):
        super(SimpleCNN, self).__init__()
        
        # Encoder (downsampling path)
        # Block 1: 28x28 -> 14x14
        self.enc_conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.enc_bn1 = nn.BatchNorm2d(32)
        self.enc_relu1 = nn.ReLU()
        self.enc_pool1 = nn.MaxPool2d(2, 2)
        
        # Block 2: 14x14 -> 7x7
        self.enc_conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.enc_bn2 = nn.BatchNorm2d(64)
        self.enc_relu2 = nn.ReLU()
        self.enc_pool2 = nn.MaxPool2d(2, 2)
        
        # Bottleneck: 7x7
        self.bottleneck_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bottleneck_bn = nn.BatchNorm2d(128)
        self.bottleneck_relu = nn.ReLU()
        
        # Decoder (upsampling path)
        # Block 1: 7x7 -> 14x14
        self.dec_upsample1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.dec_bn1 = nn.BatchNorm2d(64)
        self.dec_relu1 = nn.ReLU()
        
        # Block 2: 14x14 -> 28x28
        self.dec_upsample2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec_conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.dec_bn2 = nn.BatchNorm2d(32)
        self.dec_relu2 = nn.ReLU()
        
        # Final output layer
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        # Block 1
        x = self.enc_conv1(x)      # (batch, 32, 28, 28)
        x = self.enc_bn1(x)
        x = self.enc_relu1(x)
        x = self.enc_pool1(x)      # (batch, 32, 14, 14)
        
        # Block 2
        x = self.enc_conv2(x)      # (batch, 64, 14, 14)
        x = self.enc_bn2(x)
        x = self.enc_relu2(x)
        x = self.enc_pool2(x)      # (batch, 64, 7, 7)
        
        # Bottleneck
        x = self.bottleneck_conv(x)  # (batch, 128, 7, 7)
        x = self.bottleneck_bn(x)
        x = self.bottleneck_relu(x)
        
        # Decoder
        # Block 1
        x = self.dec_upsample1(x)  # (batch, 64, 14, 14)
        x = self.dec_conv1(x)      # (batch, 64, 14, 14)
        x = self.dec_bn1(x)
        x = self.dec_relu1(x)
        
        # Block 2
        x = self.dec_upsample2(x)  # (batch, 32, 28, 28)
        x = self.dec_conv2(x)      # (batch, 32, 28, 28)
        x = self.dec_bn2(x)
        x = self.dec_relu2(x)
        
        # Output
        x = self.out_conv(x)       # (batch, 1, 28, 28)
        x = torch.sigmoid(x)
        
        return x

class TinyUNet(nn.Module):
    """
    Tiny U-Net for segmentation of 28x28 images.
    Optimized for small images and simple segmentation tasks.
    """
    def __init__(self, in_channels=3, out_channels=1, base_channels=16):
        super(TinyUNet, self).__init__()
        
        # Encoder (contracting path)
        self.enc1 = self.conv_block(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = self.conv_block(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = self.conv_block(base_channels * 2, base_channels * 4)
        
        # Decoder (expanding path)
        self.upconv2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = self.conv_block(base_channels * 4, base_channels * 2)
        
        self.upconv1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = self.conv_block(base_channels * 2, base_channels)
        
        # Final output layer
        self.out = nn.Conv2d(base_channels, out_channels, 1)
        
    def conv_block(self, in_channels, out_channels):
        """Helper function to create a conv block with two conv layers"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)  # 28x28
        enc2 = self.enc2(self.pool1(enc1))  # 14x14
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool2(enc2))  # 7x7
        
        # Decoder with skip connections
        dec2 = self.upconv2(bottleneck)  # 14x14
        dec2 = torch.cat([dec2, enc2], dim=1)  # Concatenate skip connection
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)  # 28x28
        dec1 = torch.cat([dec1, enc1], dim=1)  # Concatenate skip connection
        dec1 = self.dec1(dec1)
        
        # Output
        out = torch.sigmoid(self.out(dec1))
        
        return out

def get_segmentation_model(model_name, in_channels=3, out_channels=1):
    """Get segmentation model by name."""
    if model_name == 'mlp':
        return MLPSegmentation(in_channels=in_channels, out_channels=out_channels)
    elif model_name == 'cnn':
        return SimpleCNN(in_channels=in_channels, out_channels=out_channels)
    elif model_name == 'unet':
        return TinyUNet(in_channels=in_channels, out_channels=out_channels)
    else:
        raise ValueError("Unknown segmentation model: {}".format(model_name))

def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Intersection over Union (IoU) metric for segmentation
def calculate_iou(pred_mask, true_mask, threshold=0.5):
    """
    Calculate Intersection over Union for binary segmentation masks.
    Args:
        pred_mask: Predicted segmentation mask [B, 1, H, W] or [B, H, W]
        true_mask: Ground truth segmentation mask [B, 1, H, W] or [B, H, W]
        threshold: Threshold for binarizing predictions
    Returns:
        IoU score (float)
    """
    # Convert to binary
    if torch.is_tensor(pred_mask):
        pred_binary = (pred_mask > threshold).float()
    else:
        pred_binary = (pred_mask > threshold).astype(float)
    
    if torch.is_tensor(true_mask):
        true_binary = (true_mask > 0.5).float()
    else:
        true_binary = (true_mask > 0.5).astype(float)
    
    # Flatten for easier computation
    if len(pred_binary.shape) > 2:
        pred_binary = pred_binary.view(pred_binary.size(0), -1)
        true_binary = true_binary.view(true_binary.size(0), -1)
    
    # Calculate intersection and union
    intersection = (pred_binary * true_binary).sum(dim=-1)
    union = pred_binary.sum(dim=-1) + true_binary.sum(dim=-1) - intersection
    
    # Handle case where both masks are empty
    iou = intersection / (union + 1e-8)  # Add small epsilon to avoid division by zero
    
    return iou.mean().item() if torch.is_tensor(iou) else iou.mean()

class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks.
    Better than BCE for imbalanced segmentation.
    """
    def __init__(self, smooth=1e-8):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        # Flatten predictions and targets
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        
        # Calculate intersection and union
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice_score = (2. * intersection + self.smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth)
        
        # Return dice loss (1 - dice coefficient)
        loss = 1 - dice_score.mean()
        return loss

class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice loss for better segmentation performance.
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.bce_loss = nn.BCELoss()
        self.dice_loss = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
    
    def forward(self, pred, target):
        bce = self.bce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return self.bce_weight * bce + self.dice_weight * dice