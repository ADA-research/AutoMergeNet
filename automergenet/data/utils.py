
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import numpy as np
from typing import Tuple
import os

def get_uid_from_name(name: str) -> str:
    """Convert nameformat to uid
    inputs:
        name: str       of format int_int_int_int_int_int
    returns:
        id: str         of format int_int_int_int_int"""
    uid_list = name.split("_")
    return "_".join([x for i, x in enumerate(uid_list) if i != 3])

def get_uid_from_pos_name(name):
    """Convert PL data nameformat to uid
    inputs:
        name: str       of format string_int_int_int_int_int_int
    returns:
        id: str         of format int_int_int_int_int"""
    return "_".join(name.split("_")[2:])

def normalize_with_gap(
    data: np.ndarray, enh_max: int = 100, gap: float = 0.05

) -> np.ndarray:
    """Normalize input data.
    inputs:
        data:   2d np array
        enh_max: int=100     maximum value of the normalized data
        gap: float=0.05      gap between lowest value and threshold
    returns:
        2d np array"""
    vals = data.flatten()
    no_nan_vals = vals[np.logical_not(np.isnan(vals))]

    testnorm = data - (np.mean(no_nan_vals) - np.std(no_nan_vals))
    testnorm[testnorm < 0] = np.nan

    # in order for the enh_max to arrive at 1
    testnorm /= 1 / (1 - gap) * enh_max
    testnorm += (
        gap  # in order for the lowest value above the threshold to arrive at 0.1
    )
    testnorm[testnorm > 1] = 1  # in order to saturate values > enh_max at 1.

    return np.nan_to_num(testnorm)


def split_train_set(
    data, 
    transformed_data, 
    train_idx: np.ndarray, 
    val_idx: np.ndarray,
    targets: np.ndarray, 
    batch_size: int, 
    random_seed: int = 42) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Splits the training set into train and validation sets. 
    for stacked ensemble training.
    inputs:
        data:
        transformed_data
        train_idx: np.ndarray
        targets: np.ndarray
        batch_size: int
        random_seed: int=42
    returns:
        np.ndarray, np.ndarray   (train, validation)
    """
    train_a_idx, train_b_idx = train_test_split(
        train_idx, test_size=0.5, 
        stratify=targets[train_idx], 
        random_state=random_seed)
    val_a_idx, val_b_idx = train_test_split(
        val_idx, 
        test_size=0.5, 
        stratify=targets[val_idx], 
        random_state=random_seed)

    train_a_data = torch.utils.data.Subset(transformed_data, train_a_idx)
    val_a_data = torch.utils.data.Subset(data, val_a_idx)
    train_b_data = torch.utils.data.Subset(transformed_data, train_b_idx)
    val_b_data = torch.utils.data.Subset(data, val_b_idx)

    # concat train and val
    train_val_a_data= torch.utils.data.ConcatDataset([train_a_data, val_a_data])
    train_val_b_data= torch.utils.data.ConcatDataset([train_b_data, val_b_data])

    return (
        DataLoader(
            train_a_data, 
            batch_size=batch_size, 
            shuffle=True), 
        DataLoader(
            val_a_data,
             batch_size=batch_size, 
             shuffle=True), 
        DataLoader(
            train_b_data, 
            batch_size=batch_size, 
            shuffle=True), 
        DataLoader(
            val_b_data, 
            batch_size=batch_size, 
            shuffle=True),
        DataLoader(
            train_val_a_data,
            batch_size=batch_size,
            shuffle=False),
        DataLoader(
            train_val_b_data,  
            batch_size=batch_size,
            shuffle=False)
    )

def get_dataloaders(
    data, 
    transformed_data, 
    dataset_name="xch4_orbit",
    batch_size: int = 32, 
    random_seed: int = 42, 
    stacking: bool = False,
    dataloader_shuffle=True,

    ):
    """Returns dataloaders for train, validation and test split
    to train the CNN. Transforms are applied to the train set.
    inputs:
        data: pytorch dataset
        transformed_data: pytorch dataset with transforms applied
        dataset_name: str = "xch4" | "co"        name of the dataset
        batch_size: int=32 
        random_seed: int=42
        stacking: bool = False              return dataloaders for stacked training
    returns:
        DataLoader, DataLoader, DataLoader  (train, validation, test)
        if stacking:
            DataLoader, DataLoader, DataLoader, DataLoader, DataLoader, DataLoader  
            (train_a, val_a, train_b, val_b, test_a, test_b)
    """
    if dataset_name not in ["co", "xch4"]:
        raise ValueError(
            f"dataset_name must be either 'xch4' or 'co', but is {dataset_name}")
    targets = np.array(data.img_labels.label)

    if dataset_name == "xch4":
        # dont split randomly, use defined test set
        train_idx, val_idx, test_idx = data.train_ids, data.val_ids, data.test_ids
    elif dataset_name == "co":
        # dont split randomly, use defined test set
        filenames = data.img_labels.filename.apply(
            lambda x: os.path.basename(x).split(".")[0]).tolist()
        test_idx = [i for i, x in enumerate(
            filenames) if x in data.test_names.name.tolist()]
        train_val_idx = [i for i in range(
            len(data.img_labels)) if i not in test_idx]

    if dataset_name != "xch4":
        train_idx, val_idx = train_test_split(
            train_val_idx, 
            test_size=0.2, 
            random_state=random_seed, 
            stratify=targets[train_val_idx], 
            shuffle=True
        )

    train_data = torch.utils.data.Subset(transformed_data, train_idx)
    val_data = torch.utils.data.Subset(data, val_idx)
    test_data = torch.utils.data.Subset(data, test_idx)

    train_dataloader = DataLoader(
        train_data, batch_size=batch_size, shuffle=dataloader_shuffle)
    val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=dataloader_shuffle)
    test_dataloader = DataLoader(
        test_data, batch_size=batch_size)

    if stacking:
        # now only works for xch4 orbit
        train_a_dataloader, val_a_dataloader, train_b_dataloader, val_b_dataloader, train_val_a_dataloader, train_val_b_dataloader,= split_train_set(
            data, transformed_data, train_idx,val_idx, targets, batch_size, random_seed)
        return (
            train_dataloader, 
            val_dataloader, 
            test_dataloader, 
            train_a_dataloader, 
            val_a_dataloader, 
            train_b_dataloader, 
            val_b_dataloader,
            train_val_a_dataloader,
            train_val_b_dataloader
        )

    return train_dataloader, val_dataloader, test_dataloader
