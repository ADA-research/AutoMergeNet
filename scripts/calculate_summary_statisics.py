import argparse
import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import bootstrap
from functools import partial

def get_results(basedir, baseline=False,test=False):
    # find all subdirs in basedir that don't have TEST in them
    subdirs = [
        f
        for f in os.listdir(basedir)
        if os.path.isdir(os.path.join(basedir, f)) and ("TEST" not in f)!=test and "logs" not in f
    ]
    # each has an "evaluate" folder. extract from each folder the files with "result" in them
    # and save the index in the file name
    result_dfs = []
    for subdir in subdirs:
        results_path = os.path.join(basedir, subdir, "evaluation")
        if os.path.exists(results_path):
            results_files = [f for f in os.listdir(results_path) if "results" in f and "old_" not in f]

            results_ids = [int(f.split("_")[-1].split(".")[0]) for f in results_files]
            dfs = [pd.read_csv(os.path.join(results_path, f)) for f in results_files]
            for i, df in enumerate(dfs):
                df["run"] = int(subdir.split("_")[-1])
                df["id"] = results_ids[i]

                if baseline:
                    # saved the co baseline results with slightly different folder name :$
                    if test:
                        name="_".join(subdir.split("_")[1:])
                    else:
                        name=subdir
                    df["arch"] = name.split("_")[0] if name.split("_")[0]!="100" else name.split("_")[1]
                result_dfs.append(df)

    return pd.concat(result_dfs,ignore_index=True)


def get_best_nas_run(basedir, arch=""):
    """return run id with lowest final val loss"""
    best_run_id = -1
    # in each folder, get file with "results_grid" in name
    best_loss = 100
    subdirs = [
        f
        for f in os.listdir(basedir)
        if os.path.isdir(os.path.join(basedir, f))
        and "TEST" not in f
        and "logs" not in f
        and (arch in f or arch == "")
    ]
    for subdir in subdirs:
        results_path = os.path.join(basedir, subdir)
        results_files = [f for f in os.listdir(results_path) if "results_grid" in f]
        run_id = int(subdir.split("_")[-1])
        dfs = [pd.read_csv(os.path.join(results_path, f)) for f in results_files]
        for i, df in enumerate(dfs):
            df["run"] = subdir
            df["id"] = run_id
            min_loss = pd.to_numeric(df["val_loss"],errors='coerce').min()
            if min_loss < best_loss:
                best_loss = min_loss
                best_run_id = run_id
    return best_run_id

def bootstrap_results(df,test_metric="acc", use_filtered=False):
    """Bootstrap results.
    inputs:
    - df: dataframe with results, score per configuration
    - test_metric: metric to bootstrap
    - use_filtered: whether to use filtered results/ auxiliary classifier

    returns:
    - bootstrap distribution of the best test metric
    """
    # get acc where val_acc is max per run
    best_val_acc_idx = df.groupby("run")["val_"+test_metric].idxmax()
    # get row ids
    if use_filtered:
        test_metric+="_filtered"
    best_acc_per_run = df.loc[best_val_acc_idx][test_metric]
    return bootstrap(
        data=(best_acc_per_run.values,),
        statistic=np.max,
        random_state=42,
        n_resamples=1000,
    ).bootstrap_distribution

def plot_bootstrap_results(bootstrap_samples, labels, save_dir,test_metric="acc"):
    """Plot boxplot of bootstrap samples
    inputs:
    - bootstrap_samples: list of arrays with bootstrap distribution
    - labels: list of plot labels for each array
    - save_dir: directory to save plot
    - test_metric: metric to plot
    """

    metric_dict={"acc":"Accuracy","precision":"Precision","recall":"Recall","accuracy_filtered":"Accuracy","precision_filtered":"Precision","recall_filtered":"Recall"}
    label_dict={"fusion":"CNN","banet":"BANet","epsanet":"EpsaNet","resnet":"ResNet","mobilenet":"MobileNetv2","NAS":"AutoMergeNet","cvt":"CvT"}
    plt.rcParams.update({'font.size': 14})
    bootstrap_reformatted=[arr.squeeze() for arr in bootstrap_samples]
    dfs= [pd.DataFrame(data={metric_dict[test_metric]: arr, "Model": label_dict[label]}) for arr, label in zip(bootstrap_reformatted, labels)]
    df=pd.concat(dfs,ignore_index=True)

    # order labels alphabetically in boxplot
    for tick in plt.gca().get_xticklabels():
        tick.set_rotation(45)
        tick.set_horizontalalignment('right')
    sns.boxplot(data=df, x="Model", y=metric_dict[test_metric],order=["BANet","CNN","CvT","MobileNetv2","ResNet","EpsaNet","AutoMergeNet"])
    plt.ylim(0.5,1)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"bootstrap_boxplot_{test_metric}_{use_filtered}.pdf"))
    plt.close()

def bootstrap_and_plot(df_baseline_results,df_nas_results, save_dir, test_metric="acc",use_filtered=False):
    """ Bootstrap the results and plot boxplot
    inputs:
    - df_baseline_results: dataframe with baseline results
    - df_nas_results: dataframe with nas results
    - save_dir: directory to save plot
    - test_metric: metric to bootstrap
    - use_filtered: whether to use filtered results/ auxiliary classifier
    """
    bootstrap_samples = [
        bootstrap_results(df_baseline_results[df_baseline_results.arch == arch],test_metric=test_metric,use_filtered=use_filtered)
        for arch in df_baseline_results.arch.unique()
    ] + [bootstrap_results(df_nas_results,test_metric=test_metric,use_filtered=use_filtered)]
    labels = [arch for arch in df_baseline_results.arch.unique()]+["NAS"]
    with open(os.path.join(save_dir, f"bootstrap_samples_names_{test_metric}_{use_filtered}.pkl"), "wb") as f:
        pickle.dump((bootstrap_samples, labels), f)

    plot_bootstrap_results(bootstrap_samples, labels, args.save_dir,test_metric=test_metric)

def get_best_model_ids(run_dir, baseline_dir, save_dir,df_nas_results,df_baseline_results):
    """Get best model ids based on val loss
    inputs:
    - run_dir: directory with nas results
    - baseline_dir: directory with baseline results
    - save_dir: directory to save best model ids
    - df_nas_results: dataframe with nas results
    - df_baseline_results: dataframe with baseline results
    side effects:
        saves pickle of lists with ids (per configuration group) 
        saves a file with the results of each best model
    returns:
    - best_nas_id: run id with best val loss
    - best_nas_model_id: model id with best val loss
    - best_baseline_ids: list of run ids with best val loss per configuration group
    - best_baseline_model_ids: list of model ids with best val loss per configuration group
    """
    # load val results from search
    architectures= ["fusion","banet","resnet","epsanet","mobilenet","cvt"]
    # get run fold id with best val loss
    best_nas_id = get_best_nas_run(run_dir)
    best_baseline_ids = [
        get_best_nas_run(baseline_dir, arch)
        for arch in architectures
    ]

    nas_loss = df_nas_results[
        df_nas_results.run == best_nas_id
    ][" val_loss"].idxmin()
    best_nas_model_id = df_nas_results.loc[nas_loss].id

    baseline_losses = [
        df_baseline_results[
            (df_baseline_results.run == best_baseline_id)
            & (df_baseline_results.arch == df_baseline_results.arch.unique()[i])
        ][" val_loss"].idxmin()
        for i, best_baseline_id in enumerate(best_baseline_ids)
    ]
    best_baseline_model_ids = [
        df_baseline_results.loc[baseline_loss].id for baseline_loss in baseline_losses]

    with open(os.path.join(save_dir, "best_model_ids.pkl"), "wb") as f:
        pickle.dump(
            (
                best_nas_id,
                best_nas_model_id,
                best_baseline_ids,
                best_baseline_model_ids,
            ),
            f,
        )

    # get results files of best models
    sbm_results=[]
    with open(os.path.join(run_dir, f"200_full_{best_nas_id}", "evaluation", f"results_{best_nas_model_id}.txt"), "r") as f:
        lines=f.readlines()
        header=lines[0]
        sbm_results.append(header.rstrip()+",run_label")
        sbm_results.append(lines[1].rstrip()+",nas")

    for i, best_baseline_id in enumerate(best_baseline_ids):
        baseline_basename= f"{architectures[i]}_{best_baseline_id}"
        if "co_results" in baseline_dir:
            baseline_basename=f"100_{baseline_basename}"
        try:
            with open(os.path.join(baseline_dir, baseline_basename, "evaluation", f"results_{best_baseline_model_ids[i]}.txt"), "r") as f:
                sbm_results.append(f.readlines()[1].rstrip()+f",{architectures[i]}")
        except FileNotFoundError:
            baseline_basename= f"100_{architectures[i]}_0_{best_baseline_id}"
            with open(os.path.join(baseline_dir, baseline_basename, "evaluation", f"results_{best_baseline_model_ids[i]}.txt"), "r") as f:
                sbm_results.append(f.readlines()[1].rstrip()+f",{architectures[i]}")
    with open(os.path.join(save_dir, "best_model_results.csv"), "w") as f:
        f.writelines([result + "\n" for result in sbm_results])

    return best_nas_id, best_nas_model_id, best_baseline_ids, best_baseline_model_ids

def get_original_label(row):
    """aux function used for labelling"""
    if row.sbm>0.5:
        return 1
    return 0

def get_label(row, df):
    if row.sbm>0.5 and row.name in df.index:
        return 1
    return 0

def filter_results(df_uids, run_dir,labels,baseline=False,test=False):
    """ Combine labels of auxiliary classifier and multimodal model
    inputs:
    - df_uids: dataframe with uids filtered out by cnn
    - run_dir: directory with results
    - labels: dataframe with original labels
    - baseline: whether current results are form a baseline or not
    - test: whether to use test results

    returns:
    - dataframe with filtered results
    """
    subdirs = [
        f
        for f in os.listdir(run_dir)
        if os.path.isdir(os.path.join(run_dir, f)) and ("TEST" not in f)!=test and "logs" not in f
    ]
    filtered_results=[]
    for subdir in subdirs:
        for j in range(5):
            try:
                with open(
                        os.path.join(
                            run_dir,
                            subdir,
                            "evaluation",
                            f"uids_predictions_{j}.pkl",
                        ),
                        "rb",
                    ) as f:
                    smb_uids,smb_preds = pickle.load(f)

                df_preds= pd.DataFrame(
                    {"id": [uid for sublist in smb_uids for uid in sublist], "sbm": smb_preds.cpu().numpy().squeeze()}
                ).set_index("id")
            
                get_label_partial=partial(get_label,df=df_uids)
                df_preds["pred_label"]=df_preds.apply(get_label_partial, axis=1)

                # now add labels
                df_preds=pd.concat([df_preds,labels], axis=1,join='inner')

                # calculate features
                df_preds["orig_label"]=df_preds.apply(get_original_label, axis=1)
                false_positives=df_preds[(df_preds.label==0) & (df_preds.pred_label==1)].count()[0]
                false_negatives=df_preds[(df_preds.label==1) & (df_preds.pred_label==0)].count()[0]
                true_positives=df_preds[(df_preds.label==1) & (df_preds.pred_label==1)].count()[0]
                true_negatives=df_preds[(df_preds.label==0) & (df_preds.pred_label==0)].count()[0]

                # calculate accuracy
                # try else assign 0
                accuracy=(true_positives+true_negatives)/(true_positives+true_negatives+false_positives+false_negatives)
                precision=true_positives/(true_positives+false_positives)
                try:
                    
                    recall=true_positives/(true_positives+false_negatives)
                except ZeroDivisionError:
                    recall = 0

                filtered_results.append({"run":int(subdir.split("_")[-1]),"id":j,"acc":accuracy,"precision":precision,"recall":recall,"tp":true_positives,"fp":false_positives,"tn":true_negatives,"fn":false_negatives})
                if baseline:
                    filtered_results[-1]["arch"]=subdir.split("_")[0] if subdir.split("_")[0]!="100" else subdir.split("_")[1]
            except Exception as e:
                print(e)

    return pd.DataFrame(filtered_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap test results")
    parser.add_argument(
        "--run_dir", type=str, help="path to directory with test results"
    )
    parser.add_argument(
        "--baseline_dir", type=str, help="path to directory with baseline test results"
    )
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--save_dir", type=str, help="path to save directory")
    parser.add_argument("--save_tag",default="",help="tag to add to saved filename")
    parser.add_argument("--filtered_uids",type=str,default="",help="path to file with uids filtered out by cnn")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    if args.save_tag != "":
        args.save_tag = f"_{args.save_tag}"

    if args.bootstrap:
        df_nas_results = get_results(args.run_dir)
        df_nas_results.rename(columns={" precision":"precision"},inplace=True)
        
        df_baseline_results = get_results(args.baseline_dir, baseline=True)
        df_baseline_results.rename(columns={" precision":"precision"},inplace=True)
        
        if args.filtered_uids != "":
            df_filtered = pd.read_csv(args.filtered_uids,header=None)
            # assign column name
            df_filtered.columns=["id"]
            df_filtered.set_index("id",inplace=True)
            
            labels_path= "/data/methane_data/multi_modal_data/annotations_manual_split.csv" if "methane"in args.run_dir else "/data/co/co_dataset/updated_annotations.csv"	
            labels = pd.read_csv(labels_path,index_col=0)
            if "co" in args.run_dir:
                # convert index column
                def _get_id(row):
                    return os.path.basename(row.filename).split(".")[0]
                _labels=labels.copy().reset_index()
                _labels["id"]=_labels.apply(_get_id,axis=1)
                _labels.set_index("id",inplace=True)
                labels=_labels

            df_filtered_results=filter_results(df_filtered,args.run_dir,labels).set_index(["run","id"])
            df_filtered_baseline_results=filter_results(df_filtered,args.baseline_dir,labels,baseline=True).set_index(["arch","run","id"])
            
            # add df_filtered_results to df_nas_results, with _filtered suffix
            df_nas_results=df_nas_results.set_index(["run","id"]).join(df_filtered_results,rsuffix="_filtered").reset_index()
            df_baseline_results=df_baseline_results.set_index(["arch","run","id"]).join(df_filtered_baseline_results,rsuffix="_filtered").reset_index()

        df_nas_results.to_csv(os.path.join(args.save_dir, "nas_results.csv"),index=False)
        df_baseline_results.to_csv(os.path.join(args.save_dir, "baseline_results.csv"),index=False)

        # get per run mean and std of test metrics
        df_nas_per_run_means = df_nas_results.groupby("run").mean()
        df_nas_per_run_std=df_nas_results.groupby("run").std()
        # merge with suffixes
        df_nas_per_run=pd.merge(df_nas_per_run_means,df_nas_per_run_std, left_index=True, right_index=True,suffixes=("_mean","_std"))
        df_nas_per_run.to_csv(os.path.join(args.save_dir, "nas_results_per_run.csv"))

        df_baseline_per_run_means = df_baseline_results.groupby(["run","arch"]).mean()
        df_baseline_per_run_std=df_baseline_results.groupby(["run","arch"]).std()
        df_baseline_per_run=pd.merge(df_baseline_per_run_means,df_baseline_per_run_std, left_index=True, right_index=True,suffixes=("_mean","_std"))
        df_baseline_per_run.to_csv(os.path.join(args.save_dir, "baseline_results_per_run.csv"))

        # BOOTSTRAP
        metrics=["acc","precision","recall"]
        for metric in metrics:
            for use_filtered in [True,False]:
                bootstrap_and_plot(df_baseline_results, df_nas_results, args.save_dir, test_metric=metric,use_filtered=use_filtered)

        # DETERMINE BEST MODELS ON VAL LOSS
        best_nas_id, best_nas_model_id, best_baseline_ids, best_baseline_model_ids = get_best_model_ids(
            args.run_dir, args.baseline_dir, args.save_dir,df_nas_results,df_baseline_results
        )
        # save
        with open(os.path.join(args.save_dir, "best_model_ids.pkl"), "wb") as f:
            pickle.dump(
                (
                    best_nas_id,
                    best_nas_model_id,
                    best_baseline_ids,
                    best_baseline_model_ids,
                ),
                f,
            )

        # save numbers for tables
        # get best nas + std
        best_nas_results = df_nas_results.mean()
        best_nas_std = df_nas_results.std()
        # write to file
        filtered_metrics=metrics+[metric+"_filtered" for metric in metrics]
        with open(os.path.join(args.save_dir, "best_nas_results.txt"), "w") as f:
            f.write("metric,mean,std\n")
            for metric in filtered_metrics:
                f.write(f"{metric},{round(best_nas_results[metric],3)},{round(best_nas_std[metric],3)}\n")

        # get best baseline + std
        with open(os.path.join(args.save_dir, "best_baseline_results.txt"), "w") as f:
            f.write("arch,"+','.join(filtered_metrics)+"\n")
            for arch in df_baseline_results.arch.unique():
                best_baseline_results = df_baseline_results[df_baseline_results.arch == arch].mean()
                best_baseline_std = df_baseline_results[df_baseline_results.arch == arch].std()
            
                f.write(arch+","+','.join([str(round(best_baseline_results[metric],3))+'+-'+str(round(best_baseline_std[metric],3)) for metric in filtered_metrics])+"\n")
