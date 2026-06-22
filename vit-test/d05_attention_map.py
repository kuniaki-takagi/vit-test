# -*- coding: utf-8 -*-
# File: d05_attention_map.py
# Author: Kuniaki Takagi
# Date: 2026-06-18
"""
Show attention maps
"""
import numpy as np
import torch
import torch.nn.functional as F
import timm
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from dataset_labels import CIFAR100_CLASSES


### Initial settings ###
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
data_path = "/workspace/data/cifar100"
model_path = {
    "From-scratch" : "/workspace/data/output/train/model/100.pth",
    "Fine-tuned" : "/workspace/data/output/fine-tuning/model/40.pth"
}
model_name = "vit_tiny_patch16_224"
label_idx = 0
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
image, label = test_dataset[label_idx]
orig_image = image.permute(1, 2, 0).numpy()
orig_image = orig_image * np.array(std) + np.array(mean)
orig_image = np.clip(orig_image, 0, 1)
image = image.unsqueeze(0).to(device)
image = F.interpolate(image, size=(224, 224), mode="bicubic", align_corners=False)


### Calculate attention map ###
def patch_attention_forward(model):
    def new_forward(self, x, *args, **kwargs):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        attention_weights.append(attn.detach().cpu().numpy())
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    for block in model.blocks:
        bound_method = new_forward.__get__(block.attn, block.attn.__class__)
        setattr(block.attn, 'forward', bound_method)


MM = 1 / 25.4
fig, axes = plt.subplots(1, 3, figsize=(210*MM, 100*MM))
axes[0].imshow(orig_image)
axes[0].set_title(f"Original Image", fontsize=14)
axes[0].axis("off")
axes[0].text(0, -0.05, f"Label: {CIFAR100_CLASSES[label]}", transform=axes[0].transAxes,
             fontsize=12, ha="left", va="top")
attention_maps = []
for idx, path in enumerate(model_path.values()):
    ### Load the trained model ###
    model = timm.create_model(model_name, pretrained=False, num_classes=100)
    model = model.to(device)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ### Calculate attention map ###
    attention_weights = []
    patch_attention_forward(model)
    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)
    top3_prob, top3_idx = torch.topk(probabilities, k=3, dim=1)
    top3_prob = top3_prob.squeeze().tolist()
    top3_idx = top3_idx.squeeze().tolist()

    cleaned_weights = []
    for w in attention_weights:
        if w.ndim == 4:
            cleaned_weights.append(w[0])
        else:
            cleaned_weights.append(w)
    attention_weight = np.array(cleaned_weights)
    mean_head = np.mean(attention_weight, axis=1)
    num_nodes = mean_head.shape[1]
    mean_head = mean_head + np.eye(num_nodes)
    mean_head = mean_head / mean_head.sum(axis=-1, keepdims=True)
    v = mean_head[0]
    for n in range(1, len(mean_head)):
        v = np.matmul(mean_head[n], v)
    mask = v[0, 1:].reshape(14, 14)

    ### Resize the image ###
    mask_normalized = mask / (mask.max() + 1e-8)
    mask_tensor = torch.from_numpy(mask_normalized).unsqueeze(0).unsqueeze(0).float()
    mask_resized_tensor = F.interpolate(
        mask_tensor, 
        size=(orig_image.shape[0], orig_image.shape[1]), 
        mode="bicubic", 
        align_corners=False
    )
    attention_map = mask_resized_tensor.squeeze().numpy()
    attention_maps.append(attention_map)

    ### Show results ###
    axes[idx+1].imshow(orig_image)
    axes[idx+1].imshow(attention_maps[idx], cmap="jet", alpha=0.5)
    axes[idx+1].set_title(f"{list(model_path)[idx]}", fontsize=14)
    axes[idx+1].axis("off")
    results = f"({top3_prob[0]*100:.2f}%)  {CIFAR100_CLASSES[top3_idx[0]]}\n({top3_prob[1]*100:.2f}%)  {CIFAR100_CLASSES[top3_idx[1]]}\n({top3_prob[2]*100:.2f}%)  {CIFAR100_CLASSES[top3_idx[2]]}"
    axes[idx+1].text(0, -0.05, results, transform=axes[idx+1].transAxes, 
                     fontsize=12, ha="left", va="top")
    
plt.tight_layout()
plt.savefig(f"/workspace/data/output/attention_map({CIFAR100_CLASSES[label]}).png", bbox_inches='tight', dpi=300)
plt.close()
