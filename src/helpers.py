import torch
import torch.nn.functional as F
import yaml
import logging
from typing import List
from glob import glob
import os
from sklearn.model_selection import train_test_split
from collections import Counter

import models
import blocks

logger = logging.getLogger(__name__)

def get_splits(folder: str):
    train_folder = os.path.join(folder, "train", "**", "*")
    test_folder = os.path.join(folder, "test", "**", "*")
    val_folder = os.path.join(folder, "val", "**", "*")

    train_files = glob(train_folder, recursive=True)
    test_files = glob(test_folder, recursive=True)
    val_files = glob(val_folder, recursive=True)

    train_files = [f for f in train_files if os.path.isfile(f)]
    test_files = [f for f in test_files if os.path.isfile(f)]
    val_files = [f for f in val_files if os.path.isfile(f)]

    return train_files, test_files, val_files

def sample_key(path: str):
    # (class, file name) identifies the same underlying sample across paired datasets (e.g. MNIST and Gap MNIST)
    return (os.path.basename(os.path.dirname(path)), os.path.basename(path))

def build_splits(folder: str, split_pcts: List[float], seed, exclude_keys=None):
    """
    split_pcts are [train, val, test] fractions of the files left after `exclude_keys` are removed.
    If they sum to less than 1, the remaining files are left unused.
    """
    # collect list of all files in the folder
    files = glob(
        os.path.join(folder, "**", "*"),
        recursive=True
    )
    files = sorted(f for f in files if os.path.isfile(f))

    if exclude_keys:
        files = [f for f in files if sample_key(f) not in exclude_keys]
    print(len(files))
    labels = []
    samples = []

    # populate samples and labels
    for f in files:
        class_name = os.path.basename(os.path.dirname(f))  # Assumes Unix-style paths
        labels.append(class_name)
        samples.append(f)

    print(Counter(labels))

    # collect split information
    train_size, val_size, test_size = split_pcts

    used = train_size + val_size + test_size

    # a stratified split needs at least one sample per class, so a remainder smaller than that cannot be set aside;
    # it goes to the test set instead
    if used < 1 - 1e-6 and round(len(samples) * (1 - used)) < len(set(labels)):
        test_size = 1 - train_size - val_size
        used = 1.0

    # leave the unused remainder out so the fractions below are relative to the kept files
    if used < 1 - 1e-6:
        samples, _, labels, _ = train_test_split(
            samples, labels, train_size=used, random_state=seed, stratify=labels
        )
        train_size, val_size, test_size = train_size / used, val_size / used, test_size / used

    # build test set first
    X_temp, X_test, y_temp, y_test = train_test_split(
        samples, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    # finalize train and val splits; val_size is a fraction of the whole dataset,
    # but X_temp only holds (train_size + val_size) of it
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size / (train_size + val_size), random_state=seed, stratify=y_temp
    )

    # only return the lists of files (the labels are handled by the dataset class)
    return X_train, X_test, X_val

def load_yaml(file_path: str):
    with open(file_path, "r") as file:
        data = yaml.safe_load(file)
    return data

def build_unet(size:str, attention:bool=False, base_channels:int=32, noise_channels:int=8, norm_size:int=14):
    def unet():
        if size == "small" and attention:
            model = models.SmallAttentionUNET(
                base_channels=base_channels,
                noise_channels=noise_channels
            )
        elif size == "small" and not attention:
            model = models.SmallCustomUNET(
                base_channels=base_channels,
                noise_channels=noise_channels
            ) 

        elif size == "large" and attention:
            model = models.LargeAttentionUNET(
                base_channels=base_channels,
                noise_channels=noise_channels,
                norm_size=norm_size
            )

        elif size == "large" and not attention:
            model = models.LargeCustomUNET(
                base_channels=base_channels,
                noise_channels=noise_channels,
                norm_size=norm_size
            )

        return model
    
    return unet

def build_classifier(model_name, num_classes, split="legacy"):
    if split == "blocks":
        return blocks.build(model_name, num_classes)
    if "resnet" in model_name:
        return models.DynamicResNet(resnet_type=model_name, num_classes=num_classes)
    elif "vgg" in model_name:
        return models.DynamicVGGBlockwise(num_classes=num_classes)
    raise ValueError("Invalid model in config's `classifier.model` parameter.")

def compute_layer_loss(base_reps: List[torch.tensor], aux_reps: List[torch.tensor], labels: torch.tensor, layer: int, criterion, device: str):
    # reshape arrays 
    base_reshaped = base_reps[layer].view(base_reps[layer].size(0), -1)
    aux_reshaped = aux_reps[layer].view(aux_reps[layer].size(0), -1)

    if layer == len(base_reps) - 1:  # Output layer
        # compare against the labels instead of the output representation
        base_normed = F.one_hot(labels, base_reshaped.size(1))
        base_normed = base_normed.float()
        aux_normed = F.softmax(aux_reshaped, dim=1)
    else:  # Intermediate layers
        # compare against latent representations
        base_normed = base_reshaped / torch.norm(base_reshaped, dim=1, keepdim=True).clamp(min=1e-8)
        aux_normed = aux_reshaped / torch.norm(aux_reshaped, dim=1, keepdim=True).clamp(min=1e-8)

    return criterion(base_normed, aux_normed, device=device)
