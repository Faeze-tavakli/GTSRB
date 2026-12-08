import os
import torch
from torch.utils.data import DataLoader, random_split, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode


# Project Path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")


# 1. Calculate Mean and Std
def calculate_mean_std(dataset, batch_size=64):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    channels_sum = torch.zeros(3)
    channels_squared_sum = torch.zeros(3)
    total_pixels = 0

    print("Calculating Mean and Std on training data...")

    for images, labels in loader:

        channels_sum += images.sum(dim=[0, 2, 3])
        channels_squared_sum += (images ** 2).sum(dim=[0, 2, 3])

        total_pixels += images.size(0) * images.size(2) * images.size(3)

    mean = channels_sum / total_pixels

    std = (
        channels_squared_sum / total_pixels - mean ** 2
    ) ** 0.5

    print(f"Mean: {mean.tolist()}")
    print(f"Std:  {std.tolist()}")

    return mean, std


# 2. Get DataLoaders
def get_dataloaders(img_size=96, batch_size=64):

    # Initial Transform
    raw_transform = transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
    ])

    full_train_set = torchvision.datasets.GTSRB(
        root=DATA_ROOT,
        split="train",
        transform=raw_transform,
        download=True
    )

    # Split Train and Validation
    train_size = int(0.9 * len(full_train_set))
    val_size = len(full_train_set) - train_size

    train_subset, val_subset = random_split(
        full_train_set,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_indices = train_subset.indices
    val_indices = val_subset.indices

    print("Total samples:", len(full_train_set))
    print("Train samples:", len(train_indices))
    print("Validation samples:", len(val_indices))

    # Calculate Mean and Std
    mean, std = calculate_mean_std(
        train_subset,
        batch_size=batch_size
    )

    # Train Transform
    train_transform = transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=InterpolationMode.BICUBIC
        ),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(
            p=0.5,
            scale=(0.02, 0.15)
        ),
    ])

    # Validation and Test Transform
    test_transform = transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Create Separate Datasets
    train_dataset = torchvision.datasets.GTSRB(
        root=DATA_ROOT,
        split="train",
        transform=train_transform,
        download=False
    )

    val_dataset = torchvision.datasets.GTSRB(
        root=DATA_ROOT,
        split="train",
        transform=test_transform,
        download=False
    )

    test_dataset = torchvision.datasets.GTSRB(
        root=DATA_ROOT,
        split="test",
        transform=test_transform,
        download=True
    )

    # Apply Subsets
    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(val_dataset, val_indices)

    # DataLoaders
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    return train_loader, val_loader, test_loader