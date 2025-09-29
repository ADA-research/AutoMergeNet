"""Author: Julia Wasala
January 2023

script to run HPO for baselines using Ray Tune.
+ evaluation

"""

import os
import pickle
from argparse import ArgumentParser
from datetime import datetime

import ray
from automergenet.config.config import get_config
from automergenet.train.exp_utils import run_config_job
from automergenet.train.train_net import train_and_test_net
from dask import delayed
from dask.distributed import Client
from dask_cuda import LocalCUDACluster
from ray import tune
from ray.tune.schedulers import ASHAScheduler


def train_candidate(search_config: dict, checkpoint_dir=None):
    """Wrapper that updates the search config"""
    config = get_config(search_config["exp_config_path"])
    config.defrost()
    config.MODEL.DROP_RATE = search_config["dropout"]
    config.TRAIN.LR = search_config["lr"]
    config.TRAIN.REGULARIZATION = search_config["weight_decay"]
    config.DATA.BATCH_SIZE = search_config["batch_size"]

    if search_config["test"]:
        config.EXP.NAME = "TEST_" + config.EXP.NAME
        config.TRAIN.EPOCHS = 5
    config.freeze()

    train_and_test_net(config, val_full_metrics=True)


def save_results(exp_name, config, res, tag=""):
    # save results
    best_result = res.get_best_result("val_loss", "min")
    print("Best trial config: {}".format(best_result.config))
    time = datetime.now()

    # add model arch, merge depth and merge strategy to best config
    best_result.config["model_arch"] = config.MODEL.NAME
    best_result.config["merge_depth"] = config.MODEL.MERGE_DEPTH
    best_result.config["merge_strategy"] = config.MODEL.MERGE_STRATEGY

    config_file = os.path.join(
        config.EXP.SAVEDIR, exp_name, f"best_config.pkl_{time}_{tag}"
    )
    with open(config_file, "wb") as f:
        pickle.dump(best_result.config, f)

    # save results grid as csv
    df = res.get_dataframe()
    df.to_csv(
        os.path.join(config.EXP.SAVEDIR, exp_name, f"results_grid_{time}_{tag}.csv")
    )

def hpo(
    exp_config_path,
    num_samples: int = 200,
    testing_mode: bool = False,
    tag: str = "",
    overwrite=False,
):
    """Run HPO using Ray Tune & evaluates best model. Using defaults; so max of 100 epochs per trial.
    inputs:
        exp_config_path: path to base experimental config where info like exp name are recorded
        num_samples: int, number of samples to try
        testing mode: bool, whether to run in testing mode
        tag: str, tag to add to experiment name
        overwrite: bool, whether to overwrite existing experiments
    """
    config = get_config(exp_config_path)

    exp_name = str(num_samples) + "_" + config.EXP.NAME + f"_{tag}"
    if testing_mode:
        exp_name = "TEST_" + exp_name

    if os.path.exists(os.path.join(config.EXP.SAVEDIR, exp_name)) and not overwrite:
        print("Experiment already exists, skipping")
        return -1

    search_space = {
        "exp_config_path": exp_config_path,
        "exp_name": exp_name,
        "model_name": config.MODEL.NAME,
        "merge_depth": config.MODEL.MERGE_DEPTH,
        "merge_strategy": config.MODEL.MERGE_STRATEGY,
        "ray_tune": True,
        "test": testing_mode,
        "batch_size": tune.choice([16, 32, 64, 128, 256]),
        "lr": tune.loguniform(1e-4, 0.1),
        "dropout": tune.quniform(0, 0.8, 0.1),
        "weight_decay": tune.loguniform(1e-4, 0.1),
    }

    ray.init(log_to_driver=False)

    scheduler = ASHAScheduler(max_t=config.TRAIN.EPOCHS, grace_period=10)

    # report once every 5 minutes
    reporter = tune.CLIReporter(max_report_frequency=300)

    tuner = tune.Tuner(
        tune.with_resources(
            tune.with_parameters(train_candidate), resources={"cpu": 0.5, "gpu": 1}
        ),
        tune_config=tune.TuneConfig(
            metric="val_loss",
            mode="min",
            scheduler=scheduler,
            num_samples=num_samples,
        ),
        run_config=ray.air.RunConfig(
            local_dir=config.EXP.SAVEDIR,
            name=exp_name,
            log_to_file=True,
            checkpoint_config=ray.air.CheckpointConfig(num_to_keep=1),
            progress_reporter=reporter,
        ),
        param_space=search_space,
    )
    results = tuner.fit()
    save_results(exp_name, config, results, tag=tag)
    best_result = results.get_best_result("val_loss", "min").config
    return config, best_result, exp_name


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config_path", type=str)
    parser.add_argument(
        "--id", type=int, default=0, help="id of experiment, is also used as seed"
    )
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument(
        "--test",
        action="store_true",
        help="prepends test and sets num of epochs to 5 and num samples to 2",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="this flag turns on overwrite of existing results",
    )
    args = parser.parse_args()

    if args.test:
        args.num_samples = 2

    config, best_config, exp_name = hpo(
        args.config_path,
        num_samples=args.num_samples,
        testing_mode=args.test,
        tag=args.id,
        overwrite=args.overwrite,
    )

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
