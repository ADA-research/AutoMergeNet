from ConfigSpace import (
    ConfigurationSpace,
    ForbiddenInClause,
    ForbiddenAndConjunction,
    ForbiddenEqualsClause,
)
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformIntegerHyperparameter,
    UniformFloatHyperparameter,
    Constant,
)

from automergenet.config.config import get_config
from importlib.resources import files


def get_max_merge_depth(arch: str):
    """
    get maximum merge depth of architecture from config.
    """
    model_config = get_config(files("automergenet").joinpath(f"config/{arch}.yaml"))
    return model_config.MODEL.MAX_MERGE_DEPTH


def get_configspace_full(
    exp_config_path: str,
    testing=False,
    arch=None,
    max_merge_depth=None,
) -> ConfigurationSpace:
    """
    Get configuration space for hyperparameter search.
    Architecture type, merge depth and merge strategy are hyperparameters.
    inputs:
        exp_config_path: str, path to model config
        testing: bool, whether to use testing mode
        arch: str, name of architecture to search over [fusion,resnet,banet,epsanet,mobilenet,cvt] or None if optimise arch
        max_merge_depth: int, maximum merge depth for architecture
    """
    # SEE https://github.com/ray-project/ray/blob/803c094534f487461c090b25dc458b47b818a100/doc/source/tune/examples/bohb_example.ipynb

    cs = ConfigurationSpace()
    test = Constant("test", int(testing))
    merge_strategy = CategoricalHyperparameter(
        "merge_strategy", ["concat", "add", "1x1conv"], default_value="concat"
    )

    forbidden_clause_list=[]

    if arch is None:
        architectures = ["fusion", "resnet", "banet", "epsanet", "mobilenet", "cvt"]
        model_arch = CategoricalHyperparameter(
            "model_arch", architectures, default_value="fusion"
        )

        max_merge_depths = {arch: get_max_merge_depth(arch) for arch in architectures}
        # highest max merge depth
        max_max_merge_depth = max(max_merge_depths.values())
        # okay I cannot set a default for everything, so I will set it to default for the cnn.
        merge_depth = UniformIntegerHyperparameter(
            "merge_depth", 0, max_max_merge_depth, default_value=3
        )

        # forbidden conditions for merge_depth
        # exclude all merge depths above the max for the architecture
        # only necessary when optimising architecture, too.
        forbidden_merge_depth_conditions = [
            ForbiddenAndConjunction(
                ForbiddenEqualsClause(model_arch, arch),
                ForbiddenInClause(
                    merge_depth,
                    [i for i in range(max_merge_depths[arch], max_max_merge_depth + 1)],
                ),
            )
            for arch in architectures
        ]
        forbidden_clause_list.extend(forbidden_merge_depth_conditions)

    else:
        model_arch = Constant("model_arch", arch)
        merge_depth = UniformIntegerHyperparameter(
            "merge_depth", 0, max_merge_depth, default_value=max_merge_depth // 2
        )

    ## Training hyperparams
    exp_config = Constant("exp_config_path", exp_config_path)
    # this is later raised to ppower of 2
    batch_size = UniformIntegerHyperparameter("batch_size", 4, 8)
    lr = UniformFloatHyperparameter("lr", 1e-4, 0.1)
    weight_decay = UniformFloatHyperparameter("weight_decay", 1e-4, 0.1)
    dropout = UniformFloatHyperparameter("dropout", 0, 0.8, q=0.1)

    # disable 1x1conv and add for merge depth 0, as this is not possible for depth=0
    # because there are no branches to merge.
    forbidden_clause_0 = ForbiddenEqualsClause(merge_depth, 0)
    forbidden_strategies = ForbiddenInClause(merge_strategy, ["1x1conv", "add"])
    forbidden_clause = ForbiddenAndConjunction(forbidden_clause_0, forbidden_strategies)
    forbidden_clause_list.append(forbidden_clause)

    # add hyperparams and forbidden clauses to search space
    cs.add_hyperparameters(
        [
            test,
            exp_config,
            merge_depth,
            model_arch,
            batch_size,
            lr,
            weight_decay,
            dropout,
            merge_strategy,
        ]
    )

    cs.add_forbidden_clauses(forbidden_clause_list)
    return cs
