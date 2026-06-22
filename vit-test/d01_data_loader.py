# -*- coding: utf-8 -*-
# File: d01_data_loader.py
# Author: Kuniaki Takagi
# Date: 2026-06-18
"""
Data loader 
"""
import os
import torchvision
import torchvision.transforms as transforms

data_dir = '/workspace/data/cifar100'
os.makedirs(data_dir, exist_ok=True)

train_dataset = torchvision.datasets.CIFAR100(
    root=data_dir, 
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_dataset = torchvision.datasets.CIFAR100(
    root=data_dir, 
    train=False, 
    download=True,
    transform=transforms.ToTensor()
)

print(f"Number of training data: {len(train_dataset)}")
print(f"Number of test data: {len(test_dataset)}")
