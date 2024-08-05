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
        basedir: str = "data/co_dataset",
        transform=None,
        channels=None, # has to be a list or int
        folder="images",
    ):
        """ inputs:
                annotations_file: str   path to the annotations file, has to have column with test split
                basedir: str                path to the folder containing the data
                transform: callable     transform to apply to the data
                channels: list or int   channels to use for the data
                folder: str                 folder where the data is stored: e.g. when loading normalised vs unnormalised data
            returns:
                None

        """
        self.img_labels = pd.read_csv(annotations_file)
        self.transform = transform
        self.channels = channels
        self.folder=folder
        self.basedir = basedir
        # test set names = get only rows in img_labels where test=true
        self.test_set_names = self.img_labels[self.img_labels.test == True]["uid"].reset_index()
        # check if channels is none, int  or list:
    
        if channels is not None and not isinstance(channels, list):
            if not isinstance(channels,int):
                raise ValueError(f"channels must be a list or int or None, got {channels}")
            self.channels = [channels]
        

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img = torch.as_tensor(
            np.load(os.path.join(self.basedir,self.folder, self.img_labels.iloc[idx].uid+".npy"), allow_pickle=True)).float()
        if not self.channels is None:
            img = img[self.channels]

        label = self.img_labels.iloc[idx].label
        name = os.path.basename(
            self.img_labels.iloc[idx].filename).split(".")[0]
        if self.transform:
            return self.transform(img), label, name
        return img, label, name
