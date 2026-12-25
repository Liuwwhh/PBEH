<div align="center">

# PBEH

**Prompt-driven Bit Extension Hashing**

![Python](https://img.shields.io/badge/Python-3.8-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C)
![Retrieval](https://img.shields.io/badge/Retrieval-Image%20to%20Text%20%2B%20Text%20to%20Image-267766)

[Framework](#framework) · [Setup](#setup) · [Datasets](#datasets) · [Training](#training) · [Results](#results) · [Source files](#source-files)

</div>

PBEH learns prompts for each incoming task and expands the hash code when the current space becomes crowded. For a database built with shorter codes, retrieval uses the matching prefix of each query code.

<details>
<summary>Paper abstract</summary>

Continual cross-modal hashing is critical for efficient retrieval across heterogeneous modalities in dynamic environments. Yet, existing approaches primarily focus on mitigating catastrophic forgetting, while overlooking two key challenges: 1) the hash collision arising from the excessive utilization of the Hamming space across tasks, and 2) the absence of consistency modeling for cross-modal dynamic associations. To address these challenges, we introduce Prompt-driven Bit Extension Hashing (PBEH), a novel framework that dynamically extends hash codes to prevent hash collisions and capture evolving modality-aligned semantics in continuously expanding multi-modal data. Specifically, PBEH first adaptively initializes a set of modality-shared prompts for each task, which are jointly optimized with the hashing functions to enhance model plasticity and retain task-specific knowledge, enabling continual cross-modal semantic alignment. In parallel, a dynamic Hamming space extension mechanism allocates dedicated capacity per task, alleviating bottlenecks and inter-task collisions. During retrieval, queries are encoded via the extended hash functions and matched to stored codes using a truncated strategy for compatibility. To ensure efficiency and semantic stability, only the prompts and hashing functions are updated while the pre-trained backbone remains frozen. Extensive experiments demonstrate that PBEH achieves superior and stable performance in continual cross-modal retrieval with substantially reduced computational overhead.

</details>

## Framework

![PBEH training, bit extension and retrieval with unequal code lengths](WorkFrame.png)

## Setup

The training scripts use CUDA and precomputed 512-dimensional image and text features. The commands below reproduce the project's Python and PyTorch version pins on Linux.

```bash
git clone https://github.com/Liuwwhh/PBEH.git
cd PBEH
conda create -n pbeh python=3.8 -y
conda activate pbeh
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu102
python main.py --help
```

The original PyTorch build targets CUDA 10.2. For a different GPU stack, choose a compatible [PyTorch build](https://pytorch.org/get-started/previous-versions/) and adjust the torch pin in `requirements.txt`.

## Datasets

Download the feature files for the partition you want to run. The Baidu extraction code is `2025`.

| Dataset | Balanced | Imbalanced |
| --- | --- | --- |
| MS COCO | [Download](https://pan.baidu.com/s/1uJ5DgDIJIBRownazZXOWnA?pwd=2025) | [Download](https://pan.baidu.com/s/1gzUoMh3P-hH2iNysMxWSBA?pwd=2025) |
| NUS-WIDE | [Download](https://pan.baidu.com/s/17Rn92JwYELzV4YNQ2bndmg?pwd=2025) | [Download](https://pan.baidu.com/s/1njmBa0j0EfeD_CzT0V4ZgA?pwd=2025) |

Point `--data_path` to the parent directory of `--dataset_name`. For example, `--data_path ./data --dataset_name MSCOCO` reads `./data/MSCOCO/`. The loader also accepts `MSCOCO_NoMean` and `NUSWIDE_NoMean` with their respective filename conventions.

Each task has nine HDF5-backed MATLAB files. Replace `split` with `train`, `test` or `database` and `t` with the zero-based task index. For five tasks, `t` runs from 0 to 4.

| Dataset | Filename pattern | Dataset key inside each file |
| --- | --- | --- |
| MS COCO | `split_t_image.mat`, `split_t_text.mat`, `split_t_label.mat` | `split_t_image`, `split_t_text`, **`split_t_lab`** |
| NUS-WIDE | `split_task_t_image.mat`, `split_task_t_text.mat`, `split_task_t_label.mat` | The filename without `.mat` |

For example, the first MS COCO training labels are stored under `train_0_lab` in `train_0_label.mat`. The loader transposes each matrix into sample-major order. Image, text and label rows must refer to the same samples in the same order.

## Training

Select an available GPU and assign a distinct `--runid` to each experiment.

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --data_path ./data \
  --dataset_name MSCOCO \
  --output_dir ./outputs \
  --runid coco_16 \
  --num_tasks 5 \
  --bit 16 \
  --prompt_mode share
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `--bit` | 16 | Initial number of bits per code |
| `--prompt_mode` | `share` | Use shared prompts or modality-specific prompts (`specific`) |
| `--prompt_extend_per_sample_number` | 400 | Training samples per new prompt, rounding the prompt count up |
| `--extend_bit` | 1 | Bits added when the extension rule triggers |
| `--error_samples_ratio` | 0.1 | Fraction of codes beyond half the code length from their modality center that triggers extension |
| `--epoch` / `--batch_size` | 100 / 512 | Epochs per task and training batch size |
| `--learning_rate` / `--seed` | 0.0001 / 2025 | Initial learning rate and random seed |

## Results

The trainer evaluates image-to-text (I2T) and text-to-image (T2I) retrieval using mAP@1000. At each evaluation, it compares the sum of both scores on the current task's `test` queries against the best sum so far and saves the checkpoint when the sum increases.

| Folder under `--output_dir` | Contents |
| --- | --- |
| `logs/<runid>/` | Run log and retrieval scores |
| `checkpoints/<runid>/` | Model weights for the selected checkpoint |
| `csv_result/<runid>/` | One CSV with separate I2T and T2I matrices |

Each row corresponds to a completed task. The first `num_tasks` columns give per-task scores, with zeros for unseen tasks. The next column averages the scores over the tasks seen so far.

## Source files

| File | Role |
| --- | --- |
| [main.py](main.py) | Parse arguments and run the task sequence |
| [load_data.py](load_data.py) | Read and align HDF5 feature and label matrices |
| [model.py](model.py) | Task prompts, image and text encoders, and extendable hash heads |
| [train.py](train.py) | Optimize each task, select checkpoints and evaluate retrieval |
| [utils.py](utils.py) | Compute losses and retrieval metrics, log runs and export CSV files |
