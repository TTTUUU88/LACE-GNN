import argparse
import json
import os
import subprocess
import sys

import optuna


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optuna tuning wrapper for LACE-GNN large-graph node classification."
    )
    default_project_root = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--dataset", type=str, default="books-nc")
    parser.add_argument("--data_root", type=str, default=None, help="if None -> {project_root}/data/{dataset}")
    parser.add_argument("--feat_name", type=str, default="clip", choices=["clip", "imagebind", "t5dino", "t5vit"])
    parser.add_argument("--modality", type=str, default="concat", choices=["text", "visual", "concat"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--study_name", type=str, default="lace_nc_search")
    parser.add_argument("--storage", type=str, default=None, help="Optional Optuna storage URL, e.g. sqlite:///study.db")
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default="checkpoints/optuna_nc")
    parser.add_argument("--master_port", type=int, default=29511)
    parser.add_argument("--nproc_per_node", type=int, default=4)

    parser.add_argument("--trial_epochs", type=int, default=30)
    parser.add_argument("--train_nodes_per_epoch", type=int, default=200000)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--eval_max_nodes", type=int, default=50000)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--decoder", type=str, default="mlp", choices=["mlp", "dot"])
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--fs_hidden", type=int, default=256)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--patience", type=int, default=100)

    parser.add_argument("--lr_min", type=float, default=1e-4)
    parser.add_argument("--lr_max", type=float, default=1e-2)
    parser.add_argument("--weight_decay_choices", type=str, default="0,1e-6,1e-5,1e-4")
    parser.add_argument("--num_layers_choices", type=str, default="2,3,4")
    parser.add_argument("--hidden_dim_choices", type=str, default="256,512,768,1024")
    parser.add_argument("--dropout_choices", type=str, default="0.0,0.1,0.2,0.3,0.5")

    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = os.path.join(args.project_root, "data", args.dataset)
    # Trials run with cwd=project_root, so keep every path absolute.
    args.output_dir = os.path.abspath(args.output_dir)
    args.data_root = os.path.abspath(args.data_root)
    return args


def read_trial_value(save_path):
    summary_path = save_path.replace(".pt", ".json")
    if not os.path.exists(summary_path):
        return None, {}
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    value = summary.get("best_val_macro_f1")
    if value is None or value < 0:
        return None, summary
    return float(value), summary


def run_trial(args, params, trial_number):
    trial_dir = os.path.join(args.output_dir, f"trial_{trial_number:03d}")
    os.makedirs(trial_dir, exist_ok=True)
    save_path = os.path.join(trial_dir, "lace_nc.pt")
    trial_log = os.path.join(trial_dir, "train.log")

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--master_port={args.master_port}",
        f"--nproc_per_node={args.nproc_per_node}",
        "train_multibranch_nc_large.py",
        "--project_root",
        args.project_root,
        "--dataset",
        args.dataset,
        "--data_root",
        args.data_root,
        "--feat_name",
        args.feat_name,
        "--modality",
        args.modality,
        "--device",
        args.device,
        "--seed",
        str(args.seed + trial_number),
        "--hidden_dim",
        str(params["hidden_dim"]),
        "--num_layers",
        str(params["num_layers"]),
        "--dropout",
        str(params["dropout"]),
        "--decoder",
        args.decoder,
        "--gate_hidden",
        str(args.gate_hidden),
        "--fs_hidden",
        str(args.fs_hidden),
        "--batch_size",
        str(args.batch_size),
        "--eval_batch_size",
        str(args.eval_batch_size),
        "--num_neighbors",
        str(args.num_neighbors),
        "--n_epochs",
        str(args.trial_epochs),
        "--lr",
        str(params["lr"]),
        "--weight_decay",
        str(params["weight_decay"]),
        "--grad_accum_steps",
        str(args.grad_accum_steps),
        "--train_nodes_per_epoch",
        str(args.train_nodes_per_epoch),
        "--eval_max_nodes",
        str(args.eval_max_nodes),
        "--eval_interval",
        str(args.eval_interval),
        "--full_eval_interval",
        "0",
        "--save_every",
        str(args.save_every),
        "--patience",
        str(args.patience),
        "--save_path",
        save_path,
    ]

    with open(trial_log, "w", encoding="utf-8") as f:
        f.write("COMMAND: " + " ".join(cmd) + "\n\n")
        f.flush()
        completed = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=args.project_root)

    if completed.returncode != 0:
        return None, {"error": f"training exited with code {completed.returncode}", "log": trial_log}
    value, summary = read_trial_value(save_path)
    summary["log"] = trial_log
    return value, summary


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Optuna study: {args.study_name}")
    print(f"Dataset: {args.data_root} | feat={args.feat_name} | modality={args.modality}")
    print(f"Trials: {args.n_trials} | nproc_per_node={args.nproc_per_node}")
    print(f"Output: {args.output_dir}", flush=True)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    wd_choices = parse_float_list(args.weight_decay_choices)
    layer_choices = parse_int_list(args.num_layers_choices)
    hidden_choices = parse_int_list(args.hidden_dim_choices)
    dropout_choices = parse_float_list(args.dropout_choices)

    for _ in range(args.n_trials):
        trial = study.ask()
        params = {
            "lr": trial.suggest_float("lr", args.lr_min, args.lr_max, log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", wd_choices),
            "num_layers": trial.suggest_categorical("num_layers", layer_choices),
            "hidden_dim": trial.suggest_categorical("hidden_dim", hidden_choices),
            "dropout": trial.suggest_categorical("dropout", dropout_choices),
        }
        print(f"\nTrial {trial.number} params: {params}", flush=True)
        value, summary = run_trial(args, params, trial.number)

        if value is None:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            result = {"trial": trial.number, "params": params, "state": "FAIL", "summary": summary}
        else:
            study.tell(trial, value)
            result = {"trial": trial.number, "params": params, "state": "COMPLETE", "value": value, "summary": summary}

        with open(os.path.join(args.output_dir, "trials.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

        complete_trials = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        if complete_trials:
            best = study.best_trial
            best_payload = {
                "best_trial": best.number,
                "best_value": best.value,
                "best_params": best.params,
                "study_name": args.study_name,
            }
            with open(os.path.join(args.output_dir, "best_params.json"), "w", encoding="utf-8") as f:
                json.dump(best_payload, f, ensure_ascii=False, indent=2)
            print(f"Best so far: trial={best.number} value={best.value:.6f} params={best.params}", flush=True)


if __name__ == "__main__":
    main()
