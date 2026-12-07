import argparse
import json
import os
from types import SimpleNamespace

import dgl
import optuna
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from data_lp import load_lp_dataset
from model_multibranch_lp import TeacherMMGNNMultiBranchLP
from train_multibranch_lp import to_bidirected_with_reverse_mapping
from train_multibranch_lp_large import (
    init_distributed,
    is_main_process,
    set_seed,
    train_one_run,
)


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optuna tuning for MMGNN large-graph link prediction."
    )
    default_project_root = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--dataset", type=str, default="books-lp")
    parser.add_argument("--data_root", type=str, default=None, help="if None -> {project_root}/data/{dataset}")
    parser.add_argument("--feat_name", type=str, default="clip", choices=["clip", "imagebind", "t5dino", "t5vit"])
    parser.add_argument("--modality", type=str, default="concat", choices=["text", "visual", "concat"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--study_name", type=str, default="mmgnn_book_lp_large")
    parser.add_argument("--storage", type=str, default=None, help="Optional Optuna storage URL, e.g. sqlite:///study.db")
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--output_dir", type=str, default="checkpoints/optuna_mmgnn_book_lp")

    parser.add_argument("--trial_epochs", type=int, default=30)
    parser.add_argument("--train_edges_per_epoch", type=int, default=200000)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--eval_max_edges", type=int, default=50000)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--neg_ratio", type=int, default=1)
    parser.add_argument("--decoder", type=str, default="mlp", choices=["mlp", "dot"])
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--fs_hidden", type=int, default=256)
    parser.add_argument("--save_every", type=int, default=0)

    parser.add_argument("--lr_min", type=float, default=1e-5)
    parser.add_argument("--lr_max", type=float, default=1e-2)
    parser.add_argument("--weight_decay_choices", type=str, default="0,1e-6,1e-5,1e-4")
    parser.add_argument("--num_layers_choices", type=str, default="1,2,3,4")
    parser.add_argument("--hidden_dim_choices", type=str, default="128,256,512")
    parser.add_argument("--dropout_choices", type=str, default="0.0,0.1,0.2")

    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = os.path.join(args.project_root, "data", args.dataset)
    return args


def broadcast_object(obj, src=0):
    payload = [obj]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def make_trial_args(base_args, params, trial_idx):
    save_path = os.path.join(base_args.output_dir, f"trial_{trial_idx:03d}", "mmgnn_lp.pt")
    return SimpleNamespace(
        project_root=base_args.project_root,
        dataset=base_args.dataset,
        data_root=base_args.data_root,
        feat_name=base_args.feat_name,
        modality=base_args.modality,
        hidden_dim=params["hidden_dim"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
        decoder=base_args.decoder,
        gate_hidden=base_args.gate_hidden,
        fs_hidden=base_args.fs_hidden,
        batch_size=base_args.batch_size,
        num_neighbors=base_args.num_neighbors,
        neg_ratio=base_args.neg_ratio,
        n_epochs=base_args.trial_epochs,
        lr=params["lr"],
        weight_decay=params["weight_decay"],
        eval_batch_size=base_args.eval_batch_size,
        log_steps=1,
        device=base_args.device,
        seed=base_args.seed + trial_idx,
        save_path=save_path,
        grad_accum_steps=base_args.grad_accum_steps,
        train_edges_per_epoch=base_args.train_edges_per_epoch,
        eval_max_edges=base_args.eval_max_edges,
        full_eval_interval=0,
        eval_interval=base_args.eval_interval,
        save_every=base_args.save_every,
        final_full_eval=False,
    )


def read_trial_value(save_path):
    summary_path = save_path.replace(".pt", ".json")
    if not os.path.exists(summary_path):
        return None, {}
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    value = summary.get("best_val_mrr")
    if value is None or value < 0:
        return None, summary
    return float(value), summary


def main():
    args = parse_args()
    distributed, rank, local_rank, world_size = init_distributed()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    if distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if is_main_process(rank):
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"Optuna study: {args.study_name}")
        print(f"Dataset: {args.data_root} | feat={args.feat_name} | modality={args.modality}")
        print(f"Trials: {args.n_trials} | world_size={world_size}")
        print(
            "Routine eval uses sampled validation/test edges: "
            f"{args.eval_max_edges}, every {args.eval_interval} epoch(s)."
        )

    graph, x_dict, edge_split = load_lp_dataset(args.data_root, args.feat_name)
    modalities = ["text", "visual"] if args.modality == "concat" else [args.modality]
    for modality in modalities:
        graph.ndata[modality] = x_dict[modality]

    graph = dgl.remove_self_loop(graph)
    graph, reverse_eids = to_bidirected_with_reverse_mapping(graph)
    graph = graph.to(device)
    reverse_eids = reverse_eids.to(device)
    seed_edges = torch.arange(graph.num_edges(), device=device)
    in_dims = {modality: x_dict[modality].shape[1] for modality in modalities}

    if is_main_process(rank):
        study = optuna.create_study(
            study_name=args.study_name,
            storage=args.storage,
            direction="maximize",
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=args.seed),
        )
        completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    else:
        study = None
        completed = None

    if distributed:
        completed = broadcast_object(completed, src=0)

    wd_choices = parse_float_list(args.weight_decay_choices)
    layer_choices = parse_int_list(args.num_layers_choices)
    hidden_choices = parse_int_list(args.hidden_dim_choices)
    dropout_choices = parse_float_list(args.dropout_choices)

    for offset in range(args.n_trials):
        if is_main_process(rank):
            trial = study.ask()
            params = {
                "lr": trial.suggest_float("lr", args.lr_min, args.lr_max, log=True),
                "weight_decay": trial.suggest_categorical("weight_decay", wd_choices),
                "num_layers": trial.suggest_categorical("num_layers", layer_choices),
                "hidden_dim": trial.suggest_categorical("hidden_dim", hidden_choices),
                "dropout": trial.suggest_categorical("dropout", dropout_choices),
            }
            trial_number = trial.number
            print(f"\nTrial {trial_number} params: {params}", flush=True)
        else:
            trial = None
            params = None
            trial_number = None

        if distributed:
            params = broadcast_object(params, src=0)
            trial_number = broadcast_object(trial_number, src=0)

        trial_args = make_trial_args(args, params, trial_number)
        set_seed(trial_args.seed)
        model = TeacherMMGNNMultiBranchLP(in_dims=in_dims, cfg=trial_args, modalities=modalities).to(device)
        if distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )

        try:
            train_one_run(
                trial_args,
                device,
                graph,
                reverse_eids,
                seed_edges,
                model,
                edge_split,
                modalities,
                distributed,
                rank,
                world_size,
            )
            value, summary = read_trial_value(trial_args.save_path) if is_main_process(rank) else (None, {})
        except RuntimeError as exc:
            value = None
            summary = {"error": repr(exc)}
            if is_main_process(rank):
                print(f"Trial {trial_number} failed: {exc}", flush=True)
            if distributed:
                dist.barrier()

        del model
        torch.cuda.empty_cache()

        if is_main_process(rank):
            if value is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                result = {"trial": trial_number, "params": params, "state": "FAIL", "summary": summary}
            else:
                study.tell(trial, value)
                result = {"trial": trial_number, "params": params, "state": "COMPLETE", "value": value, "summary": summary}
            with open(os.path.join(args.output_dir, "trials.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

            complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            best = study.best_trial if complete_trials else None
            if best is not None:
                best_payload = {
                    "best_trial": best.number,
                    "best_value": best.value,
                    "best_params": best.params,
                    "study_name": args.study_name,
                }
                with open(os.path.join(args.output_dir, "best_params.json"), "w", encoding="utf-8") as f:
                    json.dump(best_payload, f, ensure_ascii=False, indent=2)
                print(f"Best so far: trial={best.number} value={best.value:.6f} params={best.params}", flush=True)

        if distributed:
            dist.barrier()

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
