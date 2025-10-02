"""Author: Julia Wasala
November 2022
Utility functions for multimodal training."""

import warnings
from typing import Callable, Dict, List, Tuple

import numpy as np
import ray
import torch
from ray.air import session
from sklearn.metrics import auc, confusion_matrix, roc_curve
from torch import nn
from torchmetrics.functional import accuracy, f1_score, precision, recall

from automergenet.model import ConvolutionalVisionTransformer


class EarlyStopper:
    """Early stopper for early stopping experiments. From: https://stackoverflow.com/questions/71998978/early-stopping-in-pytorch"""

    def __init__(self, patience: int = 10, min_delta: float = 0):
        self.patience = patience
        self.counter = 0
        self.threshold = np.inf
        self.min_delta = min_delta

    def early_stop(self, val_loss: float) -> bool:
        if val_loss < self.threshold:
            self.threshold = val_loss
            self.counter = 0
        elif val_loss > (self.threshold + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def train_epoch(
    dataloader: torch.utils.data.DataLoader,  # type: ignore
    model: nn.Module,
    loss_fn: Callable,
    optimizer: Callable,
    device: torch.device,
    epoch: int,
    early_stopper=None,
) -> float:
    """Train the model 1 epoch
    inputs:
        -- TRAINING --
        model: nn.Module                            model
        loss_fn: nn Loss function                   loss
        optimizer: torch.optim optimizer            optimizer
        device: torch.device                        device
        epoch: int                                  epoch number
        early_stopper: EarlyStopper                 early stopper
        -- DATA --
        dataloader: torch.data.DataLoader           training data

    returns:
        float: epoch loss"""

    epoch_loss = 0

    for batchnr, (X, y, uid) in enumerate(dataloader):
        label = y.unsqueeze(1).to(torch.float32).to(device)
        image = X.to(device)
        pred = model(image)
        loss = loss_fn(pred, label)

        loss.backward()
        optimizer.step()

        optimizer.zero_grad()
        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)


def train(
    train_dataloader: torch.utils.data.DataLoader,
    val_dataloader: torch.utils.data.DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.cuda.device,
    epochs: int = 100,
    val_every: int = 10,
    val_full_metrics=False,
) -> None:
    """Trains a model with early stopping.
    inputs:
        train_dataloader: torch DataLoader          training examples
        val_dataloader: torch DataLoader            validation examples
        model: nn.Sequential                        model to be trained
        loss_fn: nn Loss
        optimizer: torch.optim func
        device: torch device
        epochs: int=100
        val_every: int=10                           validate every n epochs
        val_full_metrics: bool=False                if True, return full metrics on validation loss, at every val step
    side_effects:
        Train model, update loss
    """

    early_stopper = EarlyStopper()
    if val_every != 1:
        warnings.warn("setting Val_every to 1 for early stopping")
        val_every = 1

    start_epoch = 0
    if ray.tune.is_session_enabled():
        loaded_checkpoint = session.get_checkpoint()

        if loaded_checkpoint:
            start_epoch = loaded_checkpoint.to_dict()["iteration"]
            model.load_state_dict(loaded_checkpoint.to_dict()["model"])
            optimizer.load_state_dict(loaded_checkpoint.to_dict()["optimizer"])

    for t in range(start_epoch, epochs):
        metrics = {}
        ray_metrics = {}
        train_loss = train_epoch(
            train_dataloader,
            model,
            loss_fn,
            optimizer,
            device,
            t,
        )
        metrics["train_loss"] = train_loss

        if t % val_every == 0:
            res = test(
                val_dataloader,
                model,
                loss_fn,
                device,
                full_metrics=val_full_metrics,
                epoch=t,
            )
            if val_full_metrics:
                (
                    val_loss,
                    acc,
                    precision_score,
                    recall_score,
                    f1,
                    tn,
                    fp,
                    fn,
                    tp,
                    roc_auc,
                    preds,
                    uids,
                ) = res
            else:
                val_loss, acc, precision_score, recall_score, f1, preds, uids = res

            # update metrics dict
            # used for ray tune
            metrics["val_loss"] = val_loss
            metrics["val_acc"] = acc
            metrics["val_precision"] = precision_score
            metrics["val_recall"] = recall_score
            metrics["val_f1"] = f1
            if val_full_metrics:
                metrics["val_tn"] = tn
                metrics["val_fp"] = fp
                metrics["val_fn"] = fn
                metrics["val_tp"] = tp
                metrics["val_roc_auc"] = roc_auc

            # ray tune reportin
            else:  # if not checkpoint
                if ray.tune.is_session_enabled():
                    ray_metrics = metrics.copy()
                    ray_metrics["iteration"] = t
                    session.report(ray_metrics)

            if early_stopper is not None and early_stopper.early_stop(val_loss):
                break

    return train_loss, val_loss


def test_iter(batch, model, loss_fn, device, activation, has_label=True):
    """Testing iteration,single batch
    inputs:
        batch: torch.utils.data.DataLoader batch
        model: nn.Sequential model
        loss_fn: nn Loss function
        device: torch device
        activation: nn activation function
        has_label: bool if True, batch has label
    returns:
        logits, label, loss, unique_id, grad_list
    """
    loss = None

    if has_label:
        X, y, unique_id = batch
    else:
        X, unique_id = batch
        label = None

    image = X.to(device)
    if has_label:
        label = y.unsqueeze(1).to(torch.float32).to(device)
    pred = model(image)
    logits = activation(pred)

    if has_label:
        loss = loss_fn(pred, label)

    return logits, label, loss, unique_id


def _test(
    dataloader,
    model,
    loss_fn,
    device,
    activation,
    has_label=True,
):
    """Testing loop
    inputs:
        dataloader: torch.utils.data.DataLoader   test data
        model: nn.Sequential model
        loss_fn: nn Loss function
        device: torch device
        activation: nn activation function
        has_label: bool if True, batch has label
    returns:
        pred_list, target_list, unique_ids, epoch_loss"""
    pred_list = []
    target_list = []
    unique_ids = []
    epoch_loss = 0

    for batch in dataloader:
        (
            logits,
            label,
            loss,
            unique_id,
        ) = test_iter(batch, model, loss_fn, device, activation, has_label=has_label)

        pred_list.append(logits)
        if has_label:
            target_list.append(label)
            epoch_loss += loss.item()
        unique_ids.append(unique_id)

    return pred_list, target_list, unique_ids, epoch_loss / len(dataloader)


def test(
    dataloader: torch.utils.data.DataLoader,
    model,
    loss_fn: Callable,
    device: torch.cuda.device,
    has_label=True,
    full_metrics=True,
    epoch=0,
) -> Tuple:
    """Predict data and get test scores & loss.
    inputs:
        dataloader: torch.data.DataLoader   test data
        loss_fn: nn Loss function           loss
        model: nn.Sequential                model
        device: torch.device                device
        has_label: bool                     if True, batch has label
        full_metrics: bool                  if True, return all metrics
    returns:
        float, float, float, float: accuracy, precision, recall, f1-score
        list, list:                         y_pred, unique_ids"""

    activation = nn.Sigmoid()
    model.eval()

    with torch.no_grad():
        pred_list, target_list, unique_ids, loss = _test(
            dataloader, model, loss_fn, device, activation, has_label=has_label
        )

    preds = torch.cat(pred_list, 0)
    model.train()

    if has_label:
        targets = torch.cat(target_list, 0).to(torch.int)
        acc = accuracy(preds, targets, task="binary", multidim_average="global").item()
        precision_score = precision(
            preds, targets, task="binary", multidim_average="global"
        ).item()
        recall_score = recall(preds, targets, task="binary").item()
        f1 = f1_score(preds, targets, task="binary").item()

        if full_metrics:
            cpu_preds = preds.clone().detach().cpu()
            cpu_targets = targets.clone().detach().cpu()

            tn, fp, fn, tp = confusion_matrix(
                cpu_targets.flatten(), torch.round(cpu_preds).numpy().ravel()
            ).ravel()
            fpr, tpr, thresholds = roc_curve(
                cpu_targets.flatten(), cpu_preds.numpy().ravel()
            )
            roc_auc = auc(fpr, tpr)

            return (
                loss,
                acc,
                precision_score,
                recall_score,
                f1,
                tn,
                fp,
                fn,
                tp,
                roc_auc,
                preds,
                unique_ids,
            )
        else:
            return loss, acc, precision_score, recall_score, f1, preds, unique_ids

    return loss, preds, unique_ids


def set_wd_cvt(model: ConvolutionalVisionTransformer) -> List[Dict]:
    """Set weight decay for each parameter in CVT model.
    input:
        model: CVT model
    returns:
        with_decay: list of parameters with weight decay


    This code snippet is licensed under the MIT License, it's provenance is the official CVT code,
    found at https://github.com/microsoft/CvT. The code snippet was modified to fit the needs of the
    AutoMergeNet project.


    MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE"""

    without_decay_list = ["bn", "bias", "ln"]
    without_decay_depthwise = []
    without_decay_norm = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and "bn" in without_decay_list:
            without_decay_norm.append(m.weight)
            without_decay_norm.append(m.bias)
        elif isinstance(m, nn.GroupNorm) and "gn" in without_decay_list:
            without_decay_norm.append(m.weight)
            without_decay_norm.append(m.bias)
        elif isinstance(m, nn.LayerNorm) and "ln" in without_decay_list:
            without_decay_norm.append(m.weight)
            without_decay_norm.append(m.bias)

    with_decay = []
    without_decay = []

    skip = {}
    if hasattr(model, "no_weight_decay"):
        skip = model.no_weight_decay()

    skip_keys = {}
    if hasattr(model, "no_weight_decay_keywords"):
        skip_keys = model.no_weight_decay_keywords()

    for n, p in model.named_parameters():
        ever_set = False

        if p.requires_grad is False:
            continue

        skip_flag = False
        if n in skip:
            print("=> set {} wd to 0".format(n))
            without_decay.append(p)
            skip_flag = True
        else:
            for i in skip:
                if i in n:
                    print("=> set {} wd to 0".format(n))
                    without_decay.append(p)
                    skip_flag = True

        if skip_flag:
            continue

        for i in skip_keys:
            if i in n:
                print("=> set {} wd to 0".format(n))

        if skip_flag:
            continue

        for pp in without_decay_depthwise:
            if p is pp:
                without_decay.append(p)
                ever_set = True
                break

        for pp in without_decay_norm:
            if p is pp:
                without_decay.append(p)
                ever_set = True
                break

        if (not ever_set) and "bias" in without_decay_list and n.endswith(".bias"):
            without_decay.append(p)
        elif not ever_set:
            with_decay.append(p)

    params = [{"params": with_decay}, {"params": without_decay, "weight_decay": 0.0}]
    return params


def check_keywords_in_name(name, keywords=()):
    isin = False
    for keyword in keywords:
        if keyword in name:
            isin = True
    return isin
