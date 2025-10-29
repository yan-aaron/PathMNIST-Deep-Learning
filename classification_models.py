"""
Simple CNN architectures for PathMNIST classification.
Includes MLP baseline and CNN variants for comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPModel(nn.Module):
    """
    Simple MLP model: Flatten input then run through hidden layers.
    """
    
    def __init__(self, num_classes=9):
        super(MLPModel, self).__init__()
        
        # PathMNIST images are 3x28x28 = 2352 features
        input_size = 3 * 28 * 28
        
        # TODO: Add your own MLP architecture here
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, 512)  # First hidden layer
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.15)
        
        self.fc2 = nn.Linear(512, 256)  # Second hidden layer
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.15)
        
        self.fc3 = nn.Linear(256, num_classes)  # Output layer
    
    def forward(self, x):
        # x shape: (batch_size, 3, 28, 28)
        x = self.flatten(x)  # Shape: (batch_size, 2352)
        
        x = self.fc1(x)      # Shape: (batch_size, 512)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)      # Shape: (batch_size, 256)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)      # Shape: (batch_size, 9)
        
        return x  # Logits for each class

class CNNModel(nn.Module):
    """
    Simple CNN model: TODO: Add your own architecture here
    """
    
    def __init__(self, num_classes=9):
        super(CNNModel, self).__init__()
        
        # TODO: Add your own CNN architecture here
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14 -> 7x7
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        
        # Fully connected layers
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
         # x shape: (batch_size, 3, 28, 28)
        
        # First conv block
        x = self.conv1(x)   # (batch, 32, 28, 28)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)   # (batch, 32, 14, 14)
        
        # Second conv block
        x = self.conv2(x)   # (batch, 64, 14, 14)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)   # (batch, 64, 7, 7)
        
        # Third conv block (no pooling)
        x = self.conv3(x)   # (batch, 128, 7, 7)
        x = self.bn3(x)
        x = self.relu3(x)
        
        # Classifier
        x = self.flatten(x) # (batch, 128*7*7 = 6272)
        x = self.fc1(x)     # (batch, 256)
        x = self.relu4(x)
        x = self.dropout(x)
        x = self.fc2(x)     # (batch, 9)
        
        return x  # Logits for each class

def get_model(model_name, num_classes=9):
    """Get model by name."""
    if model_name == 'mlp':
        return MLPModel(num_classes)
    elif model_name == 'cnn':
        return CNNModel(num_classes)
    else:
        #TODO: add your models names here
        raise ValueError("Unknown model: {}".format(model_name))

def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
