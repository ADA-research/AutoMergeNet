"""
Author: Julia Wasala
January 2023

function to get dataloaders for multimodal CNN training."""
from typing import List,Union
from torch.utils.data import Dataset
from .multimodaldata import MultiModalData
from .co_data import COPlumesData
from torch import nn
import torch
import random
from torchvision import transforms

from automergenet.data.utils import get_dataloaders
import os

def get_multimodal_dataloaders(
        dataset:Union[str,Dataset],
        uids: List[str] = [], 
        channels: List[int] = [0, 3, 4, 5, 6, 10, 12, 19, 31, 32, 33], 
        batch_size: int = 32, 
        random_seed: int = 42, 
        stacking: bool = False,
        folder="images",
        augmentation=True,
        dataloader_shuffle=True):

    """Returns dataloaders for train, validation and test split
    to train the CNN. Transforms are applied to the train set.
    inputs:
        dataset: str "co" or "xch4_orbit" (which is a custom split)
        uids: List[str]  list of uids to use for training
        channels: List[int]  list of channels to use for training. 
        batch_size: int=32 
        random_seed: int=42
        stacking: bool = False if True, returns dataloaders for stacking training
        folder: str="images"  directory where images are stored
        augmentation: bool=True  whether to apply augmentation
        dataloader_shuffle: bool=True  whether to shuffle the dataloaders
    returns:
        DataLoader, DataLoader, DataLoader  (train, validation, test)
        if stacking:
            DataLoader, DataLoader, DataLoader, DataLoader, DataLoader, DataLoader  (train_a, val_a, train_b, val_b, test_a, test_b)
    """

    if isinstance(dataset,str) and dataset not in ["co","xch4"]:
        raise ValueError("Invalid dataset selected")
    elif isinstance(dataset,Dataset):
        raise Warning("Loading custom dataset...")

        if not hasattr(dataset, 'transform'):
            raise AttributeError("Dataset must have transform attribute")

    torch.manual_seed(42)
    random.seed(42)
    if augmentation:
        transform = transforms.RandomChoice(
            [transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=90),
            transforms.RandomRotation(degrees=180),
            transforms.RandomRotation(degrees=270),
            nn.Sequential(transforms.RandomRotation(degrees=90),
                        transforms.RandomHorizontalFlip(p=1)),
            nn.Sequential(transforms.RandomRotation(degrees=90), transforms.RandomVerticalFlip(p=1))]
        )

    else:
        transform=None

    if stacking:
        channels=[0]

    if dataset == "xch4":
        data = MultiModalData(uids=uids, channels=channels,folder=folder)
        transformed_data = MultiModalData(
            uids=uids, channels=channels, transform=transform,folder=folder,)
        return get_dataloaders(data, transformed_data,dataset_name="xch4",batch_size=batch_size, random_seed=random_seed,stacking=stacking, dataloader_shuffle=dataloader_shuffle)
    elif dataset == "co":
        if not stacking:
            channels=None
        data = COPlumesData(channels=channels,folder=folder)
        transformed_data = COPlumesData(transform=transform,channels=channels,folder=folder)

        return get_dataloaders(data, transformed_data, dataset_name="co",batch_size=batch_size, random_seed=random_seed, stacking=stacking,dataloader_shuffle=dataloader_shuffle)
    else:
        data = dataset()
        transformed_data = dataset(transform=transform)
        return get_dataloaders(data, transformed_data, batch_size=batch_size, random_seed=random_seed, stacking=stacking,dataloader_shuffle=dataloader_shuffle)


