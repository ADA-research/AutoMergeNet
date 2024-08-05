# AutoMergeNet

This repository accompanies the paper AutoMergeNet: Reducing False Positives in Satellite Data Using Automated Image Data Fusion.

> [Note!]
> The code for re-creating the Carbon monoxide plumes dataset will be made available in a separate repository, found [here]().

The code is structured as follows:
- The `automergenet` folder contains a pip-installable package with code for:
    - Training
    - Model architectures
    - Data loading (for carbon monoxide and methane)
    - Experiment utility
- The `config` folder contains configuration files for the experiments
- The `scripts` folder contains scripts for:
    - Running the main experiments described in the paper:
        - Running and evaluating NAS (`nas_search.py`)
        - Running and evaluation the baselines (`start_hpo.py`)
        - Preparing/preprocessing methane data (`create_methane_dataset.py`). 
        - Calculating summary statistics after a set of runs has completed (e.g., multiple runs of the same experiment) (`calculate_summary_stats.py`)
- The `env.yaml` file contains the conda packages used in the experiments
        
This project runs with an MIT license. Please see the LICENSE file for more details.

> [Important!]	
> The `env.yaml` file was manually compiled. If you encounter any issues with the environment, please create a new conda environment and install the packages listed in the `env.yaml` file. We found that for pytorch cuda support specifically, you first need to install pytorch and only then install torchvision. If you attempt to install both at the same time, it might install the CPU version instead of the GPU version.