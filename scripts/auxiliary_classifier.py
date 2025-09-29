"""Author: Julia Wasala

Script to train the auxiliary classifier
"""

import os
import pickle
from argparse import ArgumentParser

import torch
from automergenet.config.config import get_config
from automergenet.data import get_multimodal_dataloaders
from automergenet.train import train_and_test_net

from dask import delayed
from dask.distributed import Client
from dask_cuda import LocalCUDACluster
from yacs.config import CfgNode as CN


def train_auxiliary_classifier(config: CN, model_seed=42):
    """Train an auxiliary classifier.
    inputs:
        config: CN                  config file with experimental settings.
        model_seed: int             random seed for reproducibility.
    """
    (
        train_dataloader,
        val_dataloader,
        test_dataloader,
        train_a_dataloader,
        val_a_dataloader,
        train_b_dataloader,
        val_b_dataloader,
        trainval_a_dataloader,
        trainval_b_dataloader,
    ) = get_multimodal_dataloaders(
        dataset=config.DATA.DATASET,
        batch_size=config.DATA.BATCH_SIZE,
        folder=config.DATA.IMG,
        augmentation=config.DATA.AUGMENTATION,
        stacking=True,
    )

    # train cnn A
    (
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        y_pred_b,
        unique_ids_b,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = train_and_test_net(
        config,
        model_seed=model_seed,
        save_tag=f"a_{model_seed}",
        custom_dataloaders=[
            train_a_dataloader,
            val_a_dataloader,
            trainval_b_dataloader,
        ],
        test_model=True,
    )

    # train cnn B, predict train a and val a
    (
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        y_pred_a,
        unique_ids_a,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = train_and_test_net(
        config,
        model_seed=model_seed,
        save_tag=f"b_{model_seed}",
        custom_dataloaders=[
            train_b_dataloader,
            val_b_dataloader,
            trainval_a_dataloader,
        ],
        test_model=True,
    )

    # train full, predict test
    (
        train_loss,
        val_loss,
        test_loss,
        acc,
        precision,
        recall,
        f1,
        tn,
        fp,
        fn,
        tp,
        roc_auc,
        test_y_pred,
        test_unique_ids,
        train_time,
        test_time,
        val_acc,
        val_precision,
        val_recall,
        val_f1,
        val_tn,
        val_fp,
        val_fn,
        val_tp,
        val_roc_auc,
        val_y_pred,
        val_unique_ids,
    ) = train_and_test_net(
        config,
        model_seed=model_seed,
        save_tag=f"full_{model_seed}",
        custom_dataloaders=[train_dataloader, val_dataloader, test_dataloader],
        test_model=True,
    )

    # cmbine predictions/ concatenate them
    y_pred = torch.cat((y_pred_a, y_pred_b, test_y_pred))
    unique_ids = (
        [uid for sublist in unique_ids_a for uid in sublist]
        + [uid for sublist in unique_ids_b for uid in sublist]
        + [uid for sublist in test_unique_ids for uid in sublist]
    )

    # save predictions
    with open(
        os.path.join(
            config.EXP.SAVEDIR, config.EXP.NAME, f"uids_predictions_{model_seed}.pkl"
        ),
        "wb",
    ) as f:
        pickle.dump((unique_ids, y_pred), f)

    # save just a list of uids where y_pred >0.5:
    with open(
        os.path.join(
            config.EXP.SAVEDIR, config.EXP.NAME, f"uids_{model_seed}_filtered.txt"
        ),
        "w",
    ) as f:
        for uid, pred in zip(unique_ids, y_pred):
            if pred > 0.5:
                f.write(uid + "\n")

    results_file = os.path.join(
        config.EXP.SAVEDIR, config.EXP.NAME, f"results_{model_seed}.txt"
    )
    with open(results_file, "w") as f:
        f.write(
            "train_loss, val_loss, test_loss,acc, precision,recall,f1,tn,fp,fn,tp,roc_auc,train_time,test_time,val_acc,val_precision,val_recall,val_f1,val_tn,val_fp,val_fn,val_tp,val_roc_auc\n"
        )
        f.write(
            f"{train_loss},{val_loss},{test_loss},{acc},{precision},{recall},{f1},{tn},{fp},{fn},{tp},{roc_auc},{train_time},{test_time},{val_acc},{val_precision},{val_recall},{val_f1},{val_tn},{val_fp},{val_fn},{val_tp},{val_roc_auc}\n"
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config_path", type=str)
    parser.add_argument("--n_retrains", type=int, default=5)
    args = parser.parse_args()

    config = get_config(args.config_path)

    os.makedirs(os.path.join(config.EXP.SAVEDIR, config.EXP.NAME), exist_ok=True)

    cluster = LocalCUDACluster(silence_logs=False)
    client = Client(cluster)

    jobs = [
        delayed(train_auxiliary_classifier)(config, model_seed=i)
        for i in range(args.n_retrains)
    ]

    res = client.compute(jobs, sync=True)
    client.close()
