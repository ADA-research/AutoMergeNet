""" Script to normalise CO dataset"""

import os
from argparse import ArgumentParser

import pandas as pd
import torch
import numpy as np

from automergenet.data.co_data import COPlumesData
from automergenet.data.utils import get_dataloaders
from torchvision import transforms
from automergenet.data.utils import normalize_with_gap
from tqdm import trange

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data_dir", default="co_dataset", type=str)
    parser.add_argument("--annotations_path", default="co_dataset/annotations.csv", type=str)
    args = parser.parse_args()

    df_annotations=pd.read_csv(args.annotations_path)

    ####################
    # TRAIN MEAN + STD #
    ####################

    data = COPlumesData(annotations_file=args.annotations_path)
    train_loader, val_loader, test_loader = get_dataloaders(
        data, data, batch_size=32)

    # https://www.kaggle.com/code/kozodoi/computing-dataset-mean-and-std/notebook
    psum = torch.tensor([0.0]*9)
    psum_sq = torch.tensor([0.0]*9)

    for inputs, _ ,_ in train_loader:
        psum += inputs[:, 1:, :, :].nansum(axis=[0, 2, 3])
        psum_sq += (inputs[:, 1:, :, :] ** 2).nansum(axis=[0, 2, 3])

    count = len(train_loader.dataset) * 32 * 32

    # total mean and STD
    total_mean = psum / count
    total_var = (psum_sq / count) - (total_mean ** 2)
    total_std = torch.sqrt(total_var)

    torch.save(total_mean, os.path.join(args.data_dir, 'train_mean.pt'))
    torch.save(total_std, os.path.join(args.data_dir, 'train_std.pt'))

    #############################
    # NORMALISE AND SAVE IMAGES #
    #############################
    os.makedirs(os.path.join(args.data_dir, 'normalised'), exist_ok=True)

    normalize = transforms.Normalize(mean=total_mean, std=total_std)
    for i in trange(len(df_annotations)):
        img = np.load(df_annotations.iloc[i].filename)
        # convert co to ppb
        ppb = img[0] * 0.028964 * 9.80665 / img[4] * 1.0e9
        enh = ppb-np.nanmean(ppb)
        normalized_img = torch.concat([torch.unsqueeze(torch.from_numpy(
            normalize_with_gap(enh)), 0), normalize(torch.from_numpy(img[1:]))], dim=0).numpy()

        medians=np.nanmedian(normalized_img, axis=(1,2))
        nan_mask=np.isnan(normalized_img)
        for j in range(len(medians)):
            normalized_img[j,nan_mask[j,:,:]]=medians[j]

        np.save(os.path.join(args.data_dir,"normalised",f"{df_annotations.iloc[i].uid}.npy"), normalized_img)
