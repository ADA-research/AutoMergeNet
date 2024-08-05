import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Tuple
import numpy as np
import os

class COPlumesData(Dataset):
    """Load the multimodal CNN training data as a PyTorch dataset."""

    def __init__(
        self,
        annotations_file: str = "updated_annotations.csv",
        test_names_file: str = "fire_test_set_names.csv",
        transform=None,
        channels=None, # has to be a list or int
        folder="",
    ):
        """ inputs:
                annotations_file: str   path to the annotations file
                test_names_file: str    path to the test set names file
                transform: callable     transform to apply to the data
                channels: list or int   channels to use for the data
                folder: str             path to the folder containing the data
            returns:
                None

        NOTE: loss weights = [1, 0.28]
        """
        self.img_labels = pd.read_csv(annotations_file)
        self.transform = transform
        self.test_names = pd.read_csv(test_names_file)
        self.channels = channels
        # check if channels is none, int  or list:

        if channels is not None and not isinstance(channels, list):
            if not isinstance(channels,int):
                raise ValueError(f"channels must be a list or int or None, got {channels}")
            self.channels = [channels]
        

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img = torch.as_tensor(
            np.load(self.img_labels.iloc[idx].filename, allow_pickle=True)).float()
        if not self.channels is None:
            img = img[self.channels]

        label = self.img_labels.iloc[idx].label
        name = os.path.basename(
            self.img_labels.iloc[idx].filename).split(".")[0]
        if self.transform:
            return self.transform(img), label, name
        return img, label, name
