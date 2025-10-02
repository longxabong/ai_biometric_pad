# face_pad/dataset.py
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_transforms(img_size=160, augment=False):
    """
    Trả về (train_transform, val_transform)
    - Nếu augment=True => áp dụng augmentation trên train
    - Val dùng deterministic transform (resize)
    """
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
        ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    ])

    return train_transform, val_transform

def build_dataloaders(data_root, img_size=160, batch_size=16, augment=False, num_workers=0):
    """
    data_root expected structure:
      data_root/
        train/real, train/spoof
        val/real, val/spoof

    Trả về (train_loader, val_loader, class_names)
    """
    train_root = os.path.join(data_root, "train")
    val_root = os.path.join(data_root, "val")

    train_t, val_t = get_transforms(img_size=img_size, augment=augment)

    train_ds = datasets.ImageFolder(train_root, transform=train_t)
    val_ds = datasets.ImageFolder(val_root, transform=val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)

    return train_loader, val_loader, train_ds.classes
