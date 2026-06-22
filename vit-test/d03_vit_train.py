# -*- coding: utf-8 -*-
# File: d03_vit_train.py
# Author: Kuniaki Takagi
# Date: 2026-06-18
"""
Training of ViT
"""
import time
import os

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset
import timm
from timm.scheduler import CosineLRScheduler
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


### Initial settings ###
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
data_path = "/workspace/data/cifar100"
output_path = "/workspace/data/output/train"
data_div = 5  # Split the dataset into specified subsets
model_name = "vit_tiny_patch16_224"
batch_size = 256
num_workers = 8
epochs = 200
lr = 1e-3
lr_min = 1e-6
weight_decay = 0.05
warmup_epochs = 5


### Preparing the ViT model ###
print(f"Loading pretrained ViT ({model_name})...")
model = timm.create_model(model_name, pretrained=False, num_classes=100)
model = model.to(device)
data_config = timm.data.resolve_model_data_config(model)
print(f"Model Data Config Applied: {data_config}\n")

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")


### Data transform ###
train_transform = transforms.Compose([
    transforms.RandomCrop((32, 32), padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=data_config["mean"], std=data_config["std"])
])
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=data_config["mean"], std=data_config["std"])
])


### Preparing DataLoader ###
train_dataset = torchvision.datasets.CIFAR100(
    root=data_path,
    train=True,
    download=False,
    transform=train_transform
)
test_dataset = torchvision.datasets.CIFAR100(
    root=data_path,
    train=False,
    download=False,
    transform=val_transform
    )
train_indices = list(range(0, len(train_dataset), data_div))
train_subset = Subset(train_dataset, train_indices)
test_indices = list(range(0, len(test_dataset), data_div))
test_subset = Subset(test_dataset, test_indices)
train_loader = torch.utils.data.DataLoader(
    train_subset, 
    batch_size=batch_size, 
    shuffle=True, 
    num_workers=num_workers, 
    pin_memory=True
    )
test_loader = torch.utils.data.DataLoader(
    test_subset, 
    batch_size=batch_size, 
    shuffle=False, 
    num_workers=num_workers, 
    pin_memory=True
    )
print(f"Train samples: {len(train_subset)} | Test samples: {len(test_subset)}\n")


### Settings of Optimizer, Loss, and Scheduler ###
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = CosineLRScheduler(
        optimizer,
        t_initial=epochs,
        lr_min=lr_min,
        warmup_lr_init=1e-7,
        warmup_t=warmup_epochs,
        cycle_limit=1
    )


### Training ###
train_losses = []
print('Start Training...')
start_time = time.perf_counter()

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    epoch_start = time.perf_counter()

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        images = torch.nn.functional.interpolate(
            images, size=(224, 224), mode="bicubic", align_corners=False)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total_train += labels.size(0)
        correct_train += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total_train
    epoch_acc = (correct_train / total_train) * 100
    train_losses.append(epoch_loss)
    scheduler.step(epoch)
    
    epoch_end = time.perf_counter()
    print(f"Epoch [{epoch+1:02d}/{epochs:02d}] "
            f"| Loss: {epoch_loss:.4f} "
            f"| Train Acc: {epoch_acc:.2f}% "
            f"| Time: {epoch_end - epoch_start:.1f}s")
    
    ### Test ###
    if (epoch + 1) % 10 == 0:
        print(f"\n Evaluating on test dataset at epoch {epoch+1}...")
        model.eval()
        top1_correct = 0
        total_samples = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                images = torch.nn.functional.interpolate(
                    images, size=(224, 224), mode="bicubic", align_corners=False)
                
                outputs = model(images)
                _, predicted = outputs.max(1)
                
                total_samples += labels.size(0)
                top1_correct += predicted.eq(labels).sum().item()

        top1_acc = (top1_correct / total_samples) * 100
        print("="*50)
        print(f"Test Top-1 Accuracy: {top1_acc:.2f}%")
        print("="*50)

        ### Save results ###
        output_path_loss = output_path + "/loss_trajectory"
        os.makedirs(output_path_loss, exist_ok=True)
        MM = 1 / 25.4
        plt.figure(figsize=(200*MM, 110*MM))
        plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o', color='b')
        plt.title(f'Training Loss Trajectory (Epoch={epoch+1})', fontsize=16)
        plt.xlabel('Epoch', fontsize=14)
        plt.ylabel('Cross Entropy Loss', fontsize=14)
        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        plt.grid(True)
        save_fig_path = output_path_loss + f"/{epoch+1}.png"
        plt.savefig(save_fig_path, dpi=150)

        ### Save the weights ###
        output_path_model = output_path + "/model"
        os.makedirs(output_path_model, exist_ok=True)
        checkpoint = {
            "epoch": epoch+1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_acc": top1_acc
        }
        save_w_path = output_path_model + f"/{epoch+1}.pth"
        torch.save(checkpoint, save_w_path)

end_time = time.perf_counter()
total_train_time = end_time - start_time
print(f"\n Training finished in {total_train_time/60.0:.1f} minutes.")
