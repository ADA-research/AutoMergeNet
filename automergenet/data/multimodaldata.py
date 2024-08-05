import pandas as pd
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from typing import Tuple
import numpy as np
import os


class MultiModalData(Dataset):
    """Load the multimodal CNN training data as a PyTorch dataset."""

    def __init__(
        self,
        annotations_file: str = f"data/multi_modal_data/annotations_manual_split.csv",
        uids=[],
        channels=[0,3,4,5,6,10,12,19,31,32,33],
        transform=None,
        basedir="data/multi_modal_data/",
        folder="images",
    ):
        """ 
        inputs:
            annotations_file: str  path to annotations file
            uids: List[str]  list of uids to use for training
            channels: List[int]  list of channels to use for training.
            transform: torchvision.transforms  transform to apply to images
            basedir: str  path to the folder containing the data
            folder: str  folder with images to use
        """
        # only used for orbit split
        self.train_ids=[]
        self.val_ids=[]
        self.test_ids=[]
        self.basedir=basedir
        self.folder=folder

        if not os.path.exists(folder):
            raise ValueError(f"Folder {folder} does not exist")
        self.folder=folder
    
        self.annotations_file=annotations_file

        self.img_labels = pd.read_csv(os.path.join(annotations_file)).sample(frac=1, random_state=42)
        if len(uids)>0:
            self.img_labels=self.img_labels[self.img_labels["id"].isin(uids)].reset_index(drop=True)

        # get ids of rows that are in train split
        self.train_ids=self.img_labels[self.img_labels["split"]=="train"].index.values
        self.val_ids=self.img_labels[self.img_labels["split"]=="val"].index.values
        self.test_ids=self.img_labels[self.img_labels["split"]=="test"].index.values

            # reset index to consecutive numbers

        self.transform = transform
        if not set(channels).issubset(set([0,3,4,5,6,10,12,19,31,32,33])):
            raise ValueError("Invalid channels selected")

        # translate "absolute" indices to "relative" indices within set of available channels
        channels_dict={key:val for val,key in enumerate([0,3,4,5,6,10,12,19,31,32,33])}

        self.channels=[channels_dict[i] for i in channels]

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int,str]:
        uid = self.img_labels.iloc[idx, 0]

        img = torch.as_tensor(np.load(os.path.join(self.basedir,self.folder, f"{uid}.npy"))[self.channels,:,:]).float()

        label = self.img_labels.iloc[idx, 1]

        if self.transform:
            return self.transform(img),label,uid
        return img, label,uid
