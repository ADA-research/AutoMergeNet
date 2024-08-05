"""General training script for candidate architectures.

Author: Julia Wasala"""

import types
from datetime import datetime
from typing import Optional

import torch
from torch import nn
from yacs.config import CfgNode as CN

from automergenet.data import get_multimodal_dataloaders
from automergenet.model import (
    ConvolutionalVisionTransformer,
    EPSANet,
    FilteringCNN,
    FusionNet,
    MobileNetV3,
    ResNet,
)
from automergenet.model.resnet.BAnet.modules import BABasicBlock, BABottleneck
from automergenet.model.resnet.utils import BasicBlock, Bottleneck
from automergenet.train.utils import test, train
from automergenet.train.weight_decay import set_wd_cvt

BLOCK_DICT = {
    "BasicBlock": BasicBlock,
    "Bottleneck": Bottleneck,
    "BABasicBlock": BABasicBlock,
    "BABottleneck": BABottleneck,
}


def get_arch(
    config: CN,
) -> nn.Module:
    """Get model architecture
    inputs:
        config: CN                  config file.
    returns:
        model: nn.Module            model architecture."""
    arch = config.MODEL.NAME
    merge_depth = config.MODEL.MERGE_DEPTH
    merge_strategy = config.MODEL.MERGE_STRATEGY
    num_channels = config.DATA.NUM_CHANNELS
    if arch == "resnet" or arch == "banet":
        return ResNet(
            merge_depth,
            merge_strategy,
            num_channels,
            layers=config.MODEL.RESNET.LAYERS,
            block=BLOCK_DICT[config.MODEL.RESNET.BLOCK],
            num_classes=config.DATA.NUM_CLASSES,
        )
    elif arch == "mobilenet":
        return MobileNetV3(
            merge_depth,
            merge_strategy,
            num_channels,
            num_classes=config.DATA.NUM_CLASSES,
        )
    elif arch == "epsanet":
        return EPSANet(
            merge_depth,
            merge_strategy,
            num_channels,
            layers=config.MODEL.RESNET.LAYERS,
            num_classes=config.DATA.NUM_CLASSES,
        )
    elif arch == "fusion":
        return FusionNet(
            merge_depth,
            merge_strategy,
            num_channels,
            num_classes=config.DATA.NUM_CLASSES,
        )
    elif arch == "cvt":
        return ConvolutionalVisionTransformer(
            merge_depth,
            merge_strategy,
            num_channels,
            num_classes=config.DATA.NUM_CLASSES,
        )
    elif arch == "auxiliary_classifier":
        return FilteringCNN()
    else:
        raise ValueError("Architecture not recognized")


def get_optim(model: nn.Module, config: CN) -> torch.optim.Optimizer:
    """Get optimizer
    inputs:
        model: nn.Module            model architecture.
        config: CN                  config file.
    returns:
        optimizer: torch.optim.Optimizer    optimizer."""
    if config.TRAIN.OPTIMIZER.NAME == "ADAMW":
        if isinstance(model, ConvolutionalVisionTransformer):
            parameters = set_wd_cvt(model)
        else:
            parameters = model.parameters()
        return torch.optim.AdamW(
            parameters,
            lr=config.TRAIN.LR,
            weight_decay=config.TRAIN.REGULARIZATION,
            eps=config.TRAIN.OPTIMIZER.EPS,
            betas=config.TRAIN.OPTIMIZER.BETAS,
        )
    else:
        raise ValueError(f"Optimizer {config.TRAIN.OPTIMIZER.NAME} not recognized")

def train_and_test_net(
    config: CN,
    uids=[],
    dataloader_shuffle=True,
    model_seed: Optional[int] = None,
    train_single_batch=False,
    custom_model=None,
    custom_dataloaders=None,
    test_model: bool = False,
    val_single_batch=False,
    val_full_metrics=False,
    save_tag="",
):
    """Train and test fusion net.
    inputs:
        config: CN              config file

        -- DATA --
        uids: List[str]         list of uids to use for training
        dataloader_shuffle: bool    whether to shuffle dataloader

        -- TRAINING --
        model_seed: int         seed for model
        train_single_batch: bool    whether to train on a single batch
        custom_model: nn.Module     custom model to use

        -- TESTING AND VALIDATION--
        test_model: bool        whether to test model
        val_single_batch: bool      whether to validate on a single batch
        val_full_metrics: bool   whether to compute full metrics on val set


    returns:
        flaot,float,float,flaot,float,float,int,int,int,int,float,torch.Tensor,list,list,list:
            test_loss,acc, precision, recall, f1,tn,fp,fn,tp,roc_auc, y_pred, unique_ids"""

    start_time = datetime.now()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.benchmark = True  # type: ignore

    # save random state to restore it later
    # ensures that you keep randomness in model,
    # but not in dataloader
    rs = torch.get_rng_state()

    torch.manual_seed(42)

    # check if custom dataloaders is not None and if it's a list of 3 dataloaders
    if custom_dataloaders is not None:
        if len(custom_dataloaders) == 3 and all(
            isinstance(x, torch.utils.data.DataLoader)
            or isinstance(x, types.GeneratorType)
            for x in custom_dataloaders
        ):
            train_dataloader, val_dataloader, test_dataloader = custom_dataloaders
            print("training with custom dataloader...")
        else:
            raise ValueError("custom_dataloaders must be a list of 3 dataloaders")
    else:
        train_dataloader, val_dataloader, test_dataloader = get_multimodal_dataloaders(
            dataset=config.DATA.DATASET,
            uids=uids,
            batch_size=config.DATA.BATCH_SIZE,
            folder=config.DATA.img_dir,
            augmentation=config.DATA.AUGMENTATION,
            dataloader_shuffle=dataloader_shuffle,
            channels=config.DATA.CHANNELS,
        )

    # set model seed if desired
    torch.set_rng_state(rs)
    if model_seed is not None:
        torch.manual_seed(model_seed)

    if custom_model is None:
        model = get_arch(config).to(device)
    else:
        model = custom_model.to(device)

    loss_weights = torch.FloatTensor(
        [config.DATA.LOSS_WEIGHTS[0] / config.DATA.LOSS_WEIGHTS[1]]
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=loss_weights).to(device)

    optimizer = get_optim(model, config)

    train_loss, val_loss = train(
        train_dataloader,
        val_dataloader,
        model,
        loss_fn,
        optimizer,
        device,
        epochs=config.TRAIN.EPOCHS,
        val_every=config.TRAIN.VAL_EVERY,
        train_single_batch=train_single_batch,
        val_single_batch=val_single_batch,
        val_full_metrics=val_full_metrics,
    )

    train_time = datetime.now() - start_time
    model_path = config.MODEL_PATH
    if config.SAVE_MODEL:
        # if save_tag != "", add tag to model name before the .pt part
        if save_tag != "":
            model_path = config.MODEL_PATH[:-3] + "_" + save_tag + ".pt"
        torch.save(model.state_dict(), model_path)

    if test_model:
        start_test = datetime.now()
        (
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
            y_pred,
            unique_ids,
        ) = test(
            test_dataloader,
            model,
            loss_fn,
            device,
        )
        test_time = datetime.now() - start_test

        (
            val_loss,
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
        ) = test(
            val_dataloader,
            model,
            loss_fn,
            device,
        )

        return (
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
            y_pred,
            unique_ids,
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
        )
    return train_loss, val_loss
