# -*- coding: utf-8 -*-
# File: d02_dataset_example.py
# Author: Kuniaki Takagi
# Date: 2026-06-18
"""
Show some examples of the dataset
"""
import os

import numpy as np
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from dataset_labels import CIFAR100_CLASSES


### Initial settings ###
data_path = "/workspace/data/cifar100"
output_path = "/workspace/data/output"
mean = (0.5071, 0.4867, 0.4408)
std = (0.2675, 0.2565, 0.2761)


### Load test data ###
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])
test_dataset = torchvision.datasets.CIFAR100(
    root=data_path,
    train=False,
    download=False,
    transform=val_transform
    )


### Show ###
MM = 1 / 25.4
fig, axes = plt.subplots(2, 2, figsize=(120*MM, 120*MM))
axes = axes.flatten()
for i in range(4):
    img, label = test_dataset[i]
    orig_image = img.permute(1, 2, 0).numpy()
    orig_image = orig_image * np.array(std) + np.array(mean)
    orig_image = np.clip(orig_image, 0, 1)
    axes[i].imshow(orig_image)
    axes[i].set_title(CIFAR100_CLASSES[label], fontsize=14)
    axes[i].axis("off")
plt.tight_layout()
os.makedirs(output_path, exist_ok=True)
plt.savefig(output_path + "/dataset_example.png", bbox_inches='tight', dpi=300)
plt.close()
