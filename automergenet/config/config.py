from yacs.config import CfgNode as CN
import os
import yaml
# also still need to actually read config....
_C = CN()

# base config
_C.BASE = ['']

# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
# Batch size for a single GPU, could be overwritten by command line argument
_C.DATA.BATCH_SIZE = 128
# path to data, could be overwritten by command line argument
_C.DATA.DATA_PATH = ''
# Dataset name

_C.DATA.DATASET = 'xch4_orbit'

# if test or training dataset
_C.DATA.HAS_LABEL=True
_C.DATA.SPLIT='test'

# Input image size
_C.DATA.IMAGE_SIZE = 32
_C.DATA.CHANNELS=[0, 3, 4, 5, 6, 10, 12, 19, 31, 32, 33]
# Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.
_C.DATA.PIN_MEMORY = True
_C.DATA.LOSS_WEIGHTS = [1, 0.32]
_C.DATA.NUM_CLASSES = 1


_C.DATA.UIDS_PATH = None

_C.DATA.AUGMENTATION=True

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Model name
_C.MODEL.NAME = 'fusion'
# merge depth
_C.MODEL.MERGE_DEPTH = 0
# max merge depth
_C.MODEL.MAX_MERGE_DEPTH = 0
# merge strategy one of 'concat', 'add', '1x1conv'
_C.MODEL.MERGE_STRATEGY = 'concat'
# Number of classes, overwritten in data preparation

# Dropout rate
_C.MODEL.DROP_RATE = 0.0


# RESNETS
_C.MODEL.RESNET = CN()
_C.MODEL.RESNET.LAYERS = [3,4,6,3]
_C.MODEL.RESNET.BLOCK = "Bottleneck"


# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------

_C.TRAIN = CN()
_C.TRAIN.EPOCHS = 300
_C.TRAIN.WARMUP_EPOCHS = 20
_C.TRAIN.REGULARIZATION = 0.
_C.TRAIN.LR = 5e-4
_C.TRAIN.WARMUP_LR = 5e-7
_C.TRAIN.MIN_LR = 5e-6

_C.TRAIN.VAL_EVERY = 1

# Optimizer
_C.TRAIN.OPTIMIZER = CN()
_C.TRAIN.OPTIMIZER.NAME = 'ADAMW'
# Optimizer Epsilon
_C.TRAIN.OPTIMIZER.EPS = 1e-8
# Optimizer Betas
_C.TRAIN.OPTIMIZER.BETAS = [0.9, 0.999]
# SGD momentum
_C.TRAIN.OPTIMIZER.MOMENTUM = 0.9
_C.TRAIN.OPTIMIZER.ALPHA = 0.9

# -----------------------------------------------------------------------------
# experiment settings
# -----------------------------------------------------------------------------
_C.EXP = CN()

# whether to train model
_C.EXP.TRAIN=False

#whether to test model
_C.EXP.TEST=True

# experiment name used for saving
_C.EXP.NAME=''

# directory to save experiments in
_C.EXP.SAVEDIR=''
_C.EXP.REPEATS=1

# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------

# Frequency to log info
_C.PRINT_FREQ = 10

# save model
_C.SAVE_MODEL = False
_C.MODEL_PATH = 'model.pt'

# for acceleration
_C.FUSED_WINDOW_PROCESS = False
_C.FUSED_LAYERNORM = False


def update_config_from_file(config, cfg_file):
    config.defrost()
    with open(cfg_file, 'r') as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    for cfg in yaml_cfg.setdefault('BASE', ['']):
        if cfg:
            update_config_from_file(
                config, os.path.join(os.path.dirname(cfg_file), cfg)
            )

    config.merge_from_file(cfg_file)
    config.freeze()

def update_config(config, args):
    # add command line arguments. for later.
    update_config_from_file(config, args.cfg)

    config.defrost()
    if args.opts:
        config.merge_from_list(args.opts)

    def _check_args(name):
        if hasattr(args, name) and eval(f'args.{name}'):
            return True
        return False

    # merge from specific arguments
    if _check_args('batch_size'):
        config.DATA.BATCH_SIZE = args.batch_size
    # can add more later
    ## Overwrite optimizer if not None, currently we use it for [fused_adam, fused_lamb]
    if _check_args('optim'):
        config.TRAIN.OPTIMIZER.NAME = args.optim

    # output folder
    # config.OUTPUT = os.path.join(config.OUTPUT, config.MODEL.NAME, config.TAG)

    config.freeze()

def get_config(filename):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = _C.clone()
    update_config_from_file(config, filename)
    return config
