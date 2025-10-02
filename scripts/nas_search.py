"""Author: Julia Wasala
January 2023

Script to run NAS search using Ray Tune.

"""

import os
import pickle
from argparse import ArgumentParser
from datetime import datetime
from functools import lru_cache

import ray
from dask import delayed
from dask.distributed import Client
from dask_cuda import LocalCUDACluster
from ray import tune
from ray.tune.logger import CSVLoggerCallback
from ray.tune.schedulers import HyperBandForBOHB
from ray.tune.search.bohb import TuneBOHB


from automergenet.config.config import get_config
from automergenet.train.exp_utils import run_config_job
from automergenet.train.train_net import train_and_test_net
from automergenet.train.search_spaces import get_configspace_full


@lru_cache(maxsize=None)
def get_uids(path):
    with open(path, "r") as f:
        uids = [uid.strip() for uid in f.readlines()]
    return uids


def train_candidate(search_config: dict, checkpoint_dir=None):
    """wrapper for train net: Tune requires that trainable only
    takes config.
    inputs:
        config: dict of config parameters           needs at least:
                                                    model config path,
                                                    merge_depth,
                                                    merge_strategy"""
    # update the model config with hyperparameters selected
    # from search space
    model_config = get_config(search_config["exp_config_path"])
    model_config.defrost()
    model_config.MODEL.MERGE_DEPTH = search_config["merge_depth"]
    model_config.MODEL.NAME = search_config["model_arch"]
    model_config.MODEL.MERGE_STRATEGY = search_config["merge_strategy"]
    model_config.MODEL.DROP_RATE = search_config["dropout"]
    model_config.TRAIN.LR = search_config["lr"]
    model_config.TRAIN.REGULARIZATION = search_config["weight_decay"]
    ## raised to power of 2 because configspace doesn't have an option to do
    # integer choices
    model_config.DATA.BATCH_SIZE = 2 ** search_config["batch_size"]

    if search_config["test"] == 1:
        model_config.TRAIN.EPOCHS = 5
    model_config.freeze()

    if model_config.DATA.UIDS_PATH is not None:
        # read without header
        uids = get_uids(model_config.DATA.UIDS_PATH)
    else:
        uids = []

    # do not set random seed for model
    # each model will be trained with different random seed
    # better representation of model performance than fixed seed
    train_and_test_net(model_config, val_full_metrics=True, uids=uids)


def save_results(exp_name, config, res, tag=""):
    # save results
    best_result = res.get_best_result("val_loss", "min").config
    print("Best trial config: {}".format(best_result))
    time = datetime.now()

    config_file = os.path.join(
        config.EXP.SAVEDIR, exp_name, f"best_config_{time}_{tag}.pkl"
    )
    with open(config_file, "wb") as f:
        pickle.dump(best_result, f)

    # save results grid as csv
    df = res.get_dataframe()
    df.to_csv(
        os.path.join(config.EXP.SAVEDIR, exp_name, f"results_grid_{time}_{tag}.csv")
    )
    return best_result


def search(
    exp_config_path,
    testing_mode: bool = False,
    num_samples: int = 10,
    tag: str = "",
    seed: int = 42,
    overwrite=True,
):
    """Run NAS using Ray Tune & evaluates best model
    inputs:
        exp_config: yacs config object with experimental details
        testing mode: bool, whether to run in testing mode
        num_samples: int, number of samples to try
        tag: str, tag to append to files written
        seed: int, random seed
        overwrite: bool, whether to overwrite existing results.

    returns:
        dict, dict, string:
            configuration of experiment updated with nas-specific values,
            config of best model,
            name of experiment
    """

    config = get_config(exp_config_path)

    exp_name = str(num_samples) + "_" + config.EXP.NAME + f"_{tag}"
    if testing_mode:
        exp_name = "TEST_" + exp_name

    if (
        not overwrite
        and os.path.exists(os.path.join(config.EXP.SAVEDIR, exp_name))
        and len(
            [
                f.name
                for f in os.scandir(os.path.join(config.EXP.SAVEDIR, exp_name))
                if "best_config" in f.name
            ]
        )
        > 0
    ):
        print("Best config found,exiting")
        # open best config
        with open(
            os.path.join(
                config.EXP.SAVEDIR,
                exp_name,
                [
                    f.name
                    for f in os.scandir(os.path.join(config.EXP.SAVEDIR, exp_name))
                    if "best_config" in f.name
                ][0],
            ),
            "rb",
        ) as f:
            best_result = pickle.load(f)
        # in this case, we want to be able to return the source config (not the loaded config)
        # if that is provided. because if we're loading an experiment, we only care about the
        # best result and exp name.

        _exp_name = str(num_samples) + "_" + config.EXP.NAME + f"_{tag}"
        if testing_mode:
            _exp_name = "TEST_" + _exp_name
        return config, best_result, _exp_name

    max_epochs = 100

    search_space = get_configspace_full(
        exp_config_path,
        max_merge_depth=config.MODEL.MAX_MERGE_DEPTH,
        arch=config.MODEL.NAME,  # None if optimise arch
        testing=testing_mode,
    )

    ray.init(include_dashboard=False)

    algo = TuneBOHB(space=search_space, metric="val_loss", mode="min", seed=seed)
    algo = tune.search.ConcurrencyLimiter(algo, max_concurrent=2)
    scheduler = HyperBandForBOHB(
        time_attr="iteration",
        max_t=max_epochs,
    )

    # report once every 5 minutes
    reporter = tune.CLIReporter(max_report_frequency=300)

    tuner = tune.Tuner(
        tune.with_resources(train_candidate, {"cpu": 0.5, "gpu": 1}),
        tune_config=tune.TuneConfig(
            metric="val_loss",
            mode="min",
            scheduler=scheduler,
            num_samples=num_samples,
            search_alg=algo,
        ),
        run_config=ray.air.RunConfig(
            local_dir=config.EXP.SAVEDIR,
            name=exp_name,
            log_to_file=True,
            stop={"iteration": max_epochs},
            checkpoint_config=ray.air.CheckpointConfig(num_to_keep=1),
            progress_reporter=reporter,
            callbacks=[CSVLoggerCallback()],
        ),
    )

    results = tuner.fit()
    best_result = save_results(exp_name, config, results, tag=tag)
    return config, best_result, exp_name


if __name__ == "__main__":
    starttime = datetime.now()
    parser = ArgumentParser()
    parser.add_argument(
        "--id", type=int, default=0, help="id of experiment, is also used as seed"
    )
    parser.add_argument("--config_path", type=str)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="this flag turns on overwrite of existing results",
    )
    parser.add_argument(
        "--n_retrains",
        type=int,
        default=5,
        help="id of experiment, is also used as seed",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="prepends test and sets num of epochs to 5 and num samples to 2",
    )
    args = parser.parse_args()

    if args.test:
        args.num_samples = 2

    config, best_config, exp_name = search(
        args.config_path,
        num_samples=args.num_samples,
        testing_mode=args.test,
        seed=args.id,
        tag=args.id,
        overwrite=args.overwrite,
    )
    endtime = datetime.now()
    print("time taken: ", endtime - starttime)

    # now evaluate the best config
    to_train = []
    for i in range(args.n_retrains):
        if not os.path.exists(
            os.path.join(config.EXP.SAVEDIR, exp_name, "evaluation", f"results_{i}.txt")
        ):
            to_train.append((config, best_config, exp_name, i))

    cluster = LocalCUDACluster()
    client = Client(cluster)
    jobs = [
        delayed(run_config_job(exp_condition, test=args.test))
        for exp_condition in to_train
    ]
    res = client.compute(jobs, sync=True)

    client.close()
