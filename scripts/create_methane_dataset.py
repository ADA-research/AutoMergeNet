"""July 2024, Julia Wąsala
Script to process methane data downloaded from
ZENODO
to get training dataset."""

from autoimfusion.data.utils import (
    normalize_with_gap,
)
from autoimfusion.data.dataloaders import get_multimodal_dataloaders
import numpy as np
import os
import pandas as pd
import xarray as xr
from argparse import ArgumentParser
import torch
from torchvision import transforms


def get_arr(ds_slice):
    """Get numpy array suitable for training
    from xarray dataset slice of a single image
    inputs:
        ds_slice: xarray dataset slice
    returns:
        arr: numpy array of shape (11, 32, 32)"""
    arr = np.empty((11, 32, 32))
    channels = [
        "xch4",
        "surface_pressure",
        "albedo_SWIR",
        "aerosol_optical_thickness_SWIR",
        "qa_value",
        "pseudo_cloud_fraction",
        "pixel_surface_area",
        "chi2",
        "landflag_science",
        "windspeed_north_v10",
        "windspeed_east_u10",
    ]
    for i, channel in enumerate(channels):
        arr[i] = ds_slice[channel].to_numpy()
    return arr


def save_image(ds_slice, dest):
    """Save image to destination folder
    inputs:
        ds_slice: xarray dataset slice
        dest: string, path to save image"""
    arr = get_arr(ds_slice)
    filename = os.path.join(dest, f"{ds_slice['unique_id'].values}.npy")
    np.save(filename, arr)


def load_netcdfs(source_dir):
    """Load netcdfs from source_dir
    inputs:
        source_dir: string, path to netcdfs
    returns:
        ds_cnn_pos: xarray dataset
        ds_cnn_neg: xarray dataset
        ds_svc_filtered: xarray dataset"""
    # load netcdfs
    ds_cnn_pos = xr.open_dataset(
        os.path.join(args.source_dir, "CNN_pos_trainingdata_with_unique_id.nc")
    )

    ds_cnn_neg = xr.open_dataset(
        os.path.join(args.source_dir, "CNN_neg_trainingdata_with_unique_id.nc")
    )

    ds_svc = xr.open_dataset(
        os.path.join(args.source_dir, "SVC_trainingdata_with_unique_id.nc")
    )
    # deduplicate unique_ids
    cnn_pos_ids = ds_cnn_pos["unique_id"].values
    cnn_neg_ids = ds_cnn_neg["unique_id"].values
    cnn_ids = np.concatenate((cnn_pos_ids, cnn_neg_ids))
    svm_ids = ds_svc["unique_id"].values

    double_ids = list(set(cnn_ids).intersection(set(svm_ids)))
    # we save everything from CNN sets, but only the images from SVM that
    # are not already in the CNN set
    filtered_ids = [id for id in svm_ids if id not in double_ids]
    # filter ds_svc_pos, drop the ones that are not in filtered_ids
    ds_svc_filtered = ds_svc.where(ds_svc.unique_id.isin(filtered_ids))
    return ds_cnn_pos, ds_cnn_neg, ds_svc_filtered


def save_dataset(source_dir, target_dir):
    ds_cnn_pos, ds_cnn_neg, ds_svc_filtered = load_netcdfs(source_dir)

    # save images
    for ds, index_name in [
        (ds_cnn_pos, "CNN_pos_trainingdata_index"),
        (ds_cnn_neg, "CNN_neg_trainingdata_index"),
        (ds_svc_filtered, "SVC_trainingdata_index"),
    ]:
        for _, ds_slice in ds.groupby(index_name):
            save_image(
                ds_slice, os.path.join(args.target_dir, "images", "unnormalised")
            )
        ds.close()


def normalise_dataset(source_dir, target_dir, annotations_filepath):
    annotations = pd.read_csv(annotations_filepath)

    ####################
    # TRAIN MEAN + STD #
    ####################
    # get multimodal dataloaders
    train, val, test = get_multimodal_dataloaders(
        dataset="xch4",
        batch_size=1,
        random_seed=42,
        stacking=False,
        folder=os.path.join(target_dir, "images", "unnormalised"),
        augmentation=False,
        dataloader_shuffle=False,
    )

    # https://www.kaggle.com/code/kozodoi/computing-dataset-mean-and-std/notebook
    # only 10 because we normalise methane a different way.
    psum = torch.tensor([0.0] * 10)
    psum_sq = torch.tensor([0.0] * 10)

    for inputs, _, _ in train:
        psum += inputs[:, 1:, :, :].nansum(axis=[0, 2, 3])
        psum_sq += (inputs[:, 1:, :, :] ** 2).nansum(axis=[0, 2, 3])

    count = len(train.dataset) * 32 * 32.0

    # total mean and STD
    total_mean = psum / count
    total_var = (psum_sq / count) - (total_mean**2)
    total_std = torch.sqrt(total_var)

    torch.save(total_mean, os.path.join(target_dir, "train_mean.pt"))
    torch.save(total_std, os.path.join(target_dir, "train_std.pt"))

    #############################
    # NORMALISE AND SAVE IMAGES #
    #############################
    normalize = transforms.Normalize(mean=total_mean, std=total_std)

    num_images = len(annotations)
    for i in range(num_images):
        uid = annotations.iloc[i, 0]

        img = np.load(os.path.join(target_dir,"images","unnormalised",f"{uid}.npy"))
        # get type of image
        normalized_img = torch.concat(
            [
                torch.unsqueeze(torch.from_numpy(normalize_with_gap(img[0])), 0),
                normalize(torch.from_numpy(img[1:])),
            ],
            dim=0,
        )
        nan_filled_img = torch.nan_to_num(normalized_img, nan=0).numpy()
        np.save(
            os.path.join(target_dir,"images","normalised",f"{uid}.npy"), nan_filled_img
        )

        if i % 1000 == 0:
            print(f"Processed {i} images")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--source_dir",
        type=str,
        default="/scratch/wasalaj/autoimfusion/data/methane_data/test_data_pipeline/netcdfs",
        help="path to input netcdfs",
    )
    parser.add_argument(
        "--target_dir",
        type=str,
        default="/scratch/wasalaj/autoimfusion/data/methane_data/test_data_pipeline/dataset",
        help="path to save images",
    )
    parser.add_argument(
        "--annotations_file",
        type=str,
        default="/scratch/wasalaj/autoimfusion/data/methane_data/multi_modal_data/annotations_manual_split.csv",
        help="path to annotations file",
    )
    args = parser.parse_args()

    os.makedirs(args.target_dir, exist_ok=True)
    os.makedirs(os.path.join(args.target_dir, "images", "unnormalised"), exist_ok=True)
    os.makedirs(os.path.join(args.target_dir, "images", "normalised"), exist_ok=True)

    df_annotations=pd.read_csv(args.annotations_file)
    uids=df_annotations.id.tolist()
    # list all filenames in the unnormalised dir
    filenames_unnormalised=os.listdir(os.path.join(args.target_dir, "images", "unnormalised"))
    filenames = [filename.split(".")[0] for filename in filenames_unnormalised]

    # check if files already exist
    if set(uids)!=set(filenames):
        print("Saving images...")
        save_dataset(args.source_dir, args.target_dir)

    normalise_dataset(args.source_dir,args.target_dir,args.annotations_file)
