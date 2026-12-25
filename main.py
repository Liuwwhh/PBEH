import argparse
import math
import os
from pathlib import Path

from load_data import get_loader
from model import HashingModel
from train import train_model
from utils import creat_result_dict, logger, run_name, save_result_dict, set_seed


def parse_bool(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate PBEH across sequential tasks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--runid", type=str, default="1", help="Subdirectory for this run.")

    parser.add_argument(
        "--data_path",
        default="/path/to/data/mat/",
        type=str,
        help="Parent directory of dataset folders.",
    )
    parser.add_argument("--output_dir", default="./outputs/", type=str)
    parser.add_argument("--epoch", default=100, type=int)
    parser.add_argument(
        "--valid",
        type=parse_bool,
        default=True,
        help="Evaluate during training to select the checkpoint.",
    )
    parser.add_argument("--valid_epoch", type=int, default=1, help="Evaluation interval in epochs.")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--feature_dim", type=int, default=512, help="Input feature dimension.")
    parser.add_argument("--num_tasks", type=int, default=5, help="Number of sequential tasks.")
    parser.add_argument("--hamming_dis_threshold", type=float, default=0.5)
    parser.add_argument(
        "--extend_hash_length",
        type=parse_bool,
        default=False,
        help="Extend before the first task. Later tasks use the data-dependent rule.",
    )

    parser.add_argument(
        "--dataset_name",
        default="MSCOCO",
        choices=("MSCOCO", "NUSWIDE", "MSCOCO_NoMean", "NUSWIDE_NoMean"),
    )
    parser.add_argument("--bit", default=16, type=int, help="Hash length in bits.")
    parser.add_argument(
        "--prompt_mode",
        default="share",
        choices=("share", "specific"),
        help="Prompt sharing across modalities.",
    )
    parser.add_argument("--prompt_extend_per_sample_number", type=int, default=400)
    parser.add_argument("--extend_bit", type=int, default=1)

    parser.add_argument("--hash_cos_sim_loss", type=float, default=0.1)
    parser.add_argument("--similartity_main_loss", type=float, default=100)
    parser.add_argument("--binary_similartity_main_loss", type=float, default=1)
    parser.add_argument("--quantify_loss", type=float, default=10)
    parser.add_argument("--contras_loss", type=float, default=1)
    parser.add_argument("--disstill_loss", type=float, default=200)
    parser.add_argument("--prompt_hash_main_loss", type=float, default=0.1)

    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--error_samples_ratio", type=float, default=0.1)

    args = parser.parse_args(argv)
    if not args.valid:
        parser.error("Training requires evaluation to save the checkpoint for each task.")
    if min(args.valid_epoch, args.epoch, args.batch_size, args.num_tasks) < 1:
        parser.error("Epochs, evaluation interval, batch size and task count must be positive.")
    args.extend_learning_rate = args.learning_rate * 0.1
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    args.dataset_path = os.path.join(args.data_path, args.dataset_name)
    log = logger(args)
    base = Path(args.output_dir)
    checkpoint_folder = base / "checkpoints" / args.runid
    csv_folder = base / "csv_result" / args.runid
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    csv_folder.mkdir(parents=True, exist_ok=True)
    name = run_name(args)
    checkpoints_path = str(checkpoint_folder / f"{name}.pth")
    result_dict = creat_result_dict(args)

    prompt_hash_list = []
    history_database_code_list_image = []
    history_database_code_list_text = []
    mode_center_image, mode_center_text = None, None
    args.current_bit = args.bit

    hashing_model = HashingModel(args).cuda()

    for task_index in range(args.num_tasks):
        input_data_par, dataloader = get_loader(args, task_index=task_index)

        init_prompt_number = math.ceil(
            input_data_par["train_image"].shape[0] / args.prompt_extend_per_sample_number
        )
        log.info(f"Initialize the number of prompts: {init_prompt_number}")

        mode_center_image, mode_center_text = train_model(
            args,
            log,
            hashing_model,
            input_data_par,
            dataloader,
            init_prompt_number,
            task_index,
            result_dict,
            checkpoints_path,
            mode_center_image,
            mode_center_text,
            history_database_code_list_image,
            history_database_code_list_text,
            prompt_hash_list,
        )
        log.info("Completed task %d of %d", task_index + 1, args.num_tasks)

    save_result_dict(args, result_dict, csv_folder)


if __name__ == "__main__":
    main()
