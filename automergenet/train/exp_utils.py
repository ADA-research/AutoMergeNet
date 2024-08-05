"""
May 2024, Julia Wasala
Utility functions for experiment management, mostly to evaluate the best configurations 
found by the NAS /HPO models
"""

import pickle
import os
from automergenet.train.train_net import train_and_test_net

from functools import lru_cache

@lru_cache(maxsize=None)
def get_uids(path):
    with open(path,"r") as f:
            uids = [uid.strip() for uid in f.readlines()]
    return uids
    
def train_candidate(model_config, search_config: dict, results_save_path: str, seed: int, test=False,baseline=False):
    """wrapper for train net: Tune requires that trainable only
    takes config.
    inputs:
        config: dict of config parameters           needs at least:
                                                    exp_config_path,
                                                    merge_depth,
                                                    merge_strategy
        search_config: dict of search parameters     
        results_save_path: str                       path to save results
        seed: int                                   seed for reproducibility
        test: bool                                  if True, only train for 5 epochs
        baseline: bool                              if True, don't raise batch size to power of 2. because of
                                                    difference definition search space nas v hpo
                                                    """

    model_config.defrost()
    model_config.MODEL.MERGE_DEPTH = search_config["merge_depth"]
    model_config.MODEL.NAME = search_config["model_arch"]
    model_config.MODEL.MERGE_STRATEGY = search_config["merge_strategy"]
    model_config.MODEL_PATH=os.path.join(results_save_path,f"model_{seed}.pt")
    model_config.SAVE_MODEL=True
    model_config.MODEL.DROP_RATE = search_config["dropout"]
    model_config.TRAIN.LR = search_config["lr"]
    model_config.TRAIN.REGULARIZATION = search_config["weight_decay"]
   
    ## raised to power of 2 because configspace doesn't have an option to do
    # integer choicse
    batch_size = 2 ** search_config["batch_size"] if not baseline else search_config["batch_size"] 
    model_config.DATA.BATCH_SIZE = batch_size

    if test:
        model_config.TRAIN.EPOCHS = 5
    
    if model_config.DATA.UIDS_PATH is not None:
        # read without header
        uids = get_uids(model_config.DATA.UIDS_PATH)
    else:
        uids = []

    model_config.EXP.TEST=True
    model_config.freeze()

    return train_and_test_net(model_config, val_full_metrics=True, model_seed=seed,test_model=True,uids=uids)

def joinuid(uid):
    """In original code of the work by schuit et al, there were two versions of the uid.
    after a specific processing step some ids got an additional integer inserted in the uid.
    as a consequence, some files have the additional integer in the uid, while others don't.
    this function removes the integer from the uid, if it is present, so that the uids can be joined"""
    split_uid=uid.split("_")
    if len(split_uid)==5:
        return uid
    return "_".join(split_uid[0:3] + split_uid[4:])

def save_results(results,save_path,i):
    train_loss, val_loss, test_loss,acc, precision, recall, f1, tn,fp,fn,tp,roc_auc,predictions, uids, _ ,train_time, test_time,val_acc, val_precision, val_recall, val_f1, val_tn,val_fp,val_fn,val_tp,val_roc_auc, val_predictions, val_uids, use_case_y_pred,use_case_unique_ids= results
    print(f"acc: {acc}, precision: {precision}, recall: {recall}, f1: {f1},train_time: {train_time}, test_time: {test_time},savepath: {save_path}, seed: {i}")

    results_file = os.path.join(save_path,f"results_{i}.txt")
    with open(results_file, "w") as f:
        f.write("train_loss, val_loss, test_loss,acc, precision,recall,f1,tn,fp,fn,tp,roc_auc,train_time,test_time,val_acc,val_precision,val_recall,val_f1,val_tn,val_fp,val_fn,val_tp,val_roc_auc\n")
        f.write(f"{train_loss},{val_loss},{test_loss},{acc},{precision},{recall},{f1},{tn},{fp},{fn},{tp},{roc_auc},{train_time},{test_time},{val_acc},{val_precision},{val_recall},{val_f1},{val_tn},{val_fp},{val_fn},{val_tp},{val_roc_auc}\n")
    # save uids and predictions
    with open(os.path.join(save_path,f"uids_predictions_{i}.pkl"), "wb") as f:
        pickle.dump((uids,predictions),f)

    with open(os.path.join(save_path,f"val_uids_predictions_{i}.pkl"), "wb") as f:
        pickle.dump((val_uids,val_predictions),f)


def run_config_job(exp_config,test=False,baseline=False):
    nas_config, best_config, folder, i = exp_config

    # create folder to save trained model results
    os.makedirs(os.path.join(nas_config.EXP.SAVEDIR, folder,"evaluation"), exist_ok=True)

    results_save_dir=os.path.join(nas_config.EXP.SAVEDIR,folder,"evaluation")

    results = train_candidate(nas_config,best_config, results_save_dir, i, test=test,baseline=baseline)
    save_results(results,results_save_dir,i=i)