import argparse
import os


def get_args():
    parser = argparse.ArgumentParser()

    # ======================
    # paths
    # ======================
    default_project_root = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--dataset", type=str, default="sports-copurchase")
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="if None -> {project_root}/data/{dataset}",
    )

    # ======================
    # data / feature
    # ======================
    parser.add_argument(
        "--feat_name",
        type=str,
        default="clip",
        choices=["clip", "imagebind", "t5dino", "t5vit"],
    )
    parser.add_argument(
        "--modality",
        type=str,
        default="concat",
        choices=["text", "visual", "concat"],
    )

    # ======================
    # model
    # ======================
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument(
        "--decoder",
        type=str,
        default="mlp",
        choices=["mlp", "dot"],
    )

    # Optional extended hyperparameters
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--fs_hidden", type=int, default=256)

    # ======================
    # training
    # ======================
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--neg_ratio", type=int, default=1)

    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--log_steps", type=int, default=1)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    # ======================
    # save
    # ======================
    parser.add_argument(
        "--save_path",
        type=str,
        default="checkpoints/lace_lp.pt",
        help="path to save the best checkpoint",
    )

    args = parser.parse_args()

    if args.data_root is None:
        args.data_root = os.path.join(args.project_root, "data", args.dataset)

    return args
