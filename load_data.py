from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class CustomDataSet(Dataset):
    def __init__(self, images, texts, labels):
        if not (len(images) == len(texts) == len(labels)):
            raise ValueError("Image, text and label matrices must have the same number of samples.")
        self.images = images
        self.texts = texts
        self.labels = labels

    def __getitem__(self, index):
        return self.images[index], self.texts[index], self.labels[index]

    def __len__(self):
        return len(self.images)


def _load_split(data_path, task_index, dataset, split):
    """Return aligned image, text and label matrices in sample-major order."""
    if dataset in ("MSCOCO", "MSCOCO_NoMean"):
        prefix = f"{split}_{task_index}"
        label_key = "lab"
    elif dataset in ("NUSWIDE", "NUSWIDE_NoMean"):
        prefix = f"{split}_task_{task_index}"
        label_key = "label"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    def read(field, key):
        path = Path(data_path) / f"{prefix}_{field}.mat"
        with h5py.File(path, "r") as source:
            matrix = source[f"{prefix}_{key}"][()]
        return torch.from_numpy(np.swapaxes(matrix, 0, 1))

    return read("image", "image"), read("text", "text"), read("label", label_key)


def get_data(data_path, task_index, dataset):
    return tuple(
        tensor
        for split in ("train", "test", "database")
        for tensor in _load_split(data_path, task_index, dataset, split)
    )


def get_loader(args, task_index):
    data, loaders = {}, {}
    for split in ("train", "test", "database"):
        tensors = _load_split(args.dataset_path, task_index, args.dataset_name, split)
        loaders[split] = DataLoader(
            CustomDataSet(*tensors), batch_size=args.batch_size, shuffle=split == "train"
        )
        for field, tensor in zip(("image", "text", "label"), tensors):
            data[f"{split}_{field}"] = tensor.cuda()
    data["num_class"] = data["train_label"].shape[1]
    data["num_sample"] = len(data["train_image"])
    return data, loaders
