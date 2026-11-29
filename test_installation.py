import torch
import numpy as np
import matplotlib
import pygame
import pettingzoo
import gymnasium

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("CUDA available:", torch.cuda.is_available())

# Simple neural network test
model = torch.nn.Sequential(
    torch.nn.Linear(4, 16),
    torch.nn.ReLU(),
    torch.nn.Linear(16, 2)
)

sample_input = torch.randn(1, 4)
output = model(sample_input)

print("Neural network output:", output)
print("Installation successful!")
