import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

COLUMNS = ["file", "crop", "disease", "comp", "crop_name", "disease_name", "comp_name"]
ALL_CSVS = ["DPD_Small_train.csv", "DPD_Small_test_seen.csv", "DPD_Small_test_unseen.csv"]


def read_csv(root, name):
    return pd.read_csv(os.path.join(root, name), header=None, names=COLUMNS)


def label_space(root):
    """Composition table (comp id -> crop id, disease id, names) from all metadata files.

    Returns a DataFrame indexed by comp id with an `unseen` flag (comp absent from train).
    """
    dfs = {n: read_csv(root, n) for n in ALL_CSVS}
    allrows = pd.concat(dfs.values())
    comps = (allrows.drop_duplicates("comp").set_index("comp").sort_index()
             [["crop", "disease", "crop_name", "disease_name", "comp_name"]])
    train_comps = set(dfs["DPD_Small_train.csv"]["comp"])
    comps["unseen"] = ~comps.index.isin(train_comps)
    crop_names = allrows.drop_duplicates("crop").set_index("crop").sort_index()["crop_name"]
    disease_names = allrows.drop_duplicates("disease").set_index("disease").sort_index()["disease_name"]
    return comps, crop_names, disease_names


def build_transforms(cfg, mean, std, train):
    size = cfg["data"]["img_size"]
    if not train:
        return T.Compose([
            T.Resize(int(round(size / 0.875))),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    a = cfg["augment"]
    tf = [T.RandomResizedCrop(size, scale=tuple(a["rrc_scale"]))]
    if a.get("hflip"):
        tf.append(T.RandomHorizontalFlip(a["hflip"]))
    if a.get("vflip"):
        tf.append(T.RandomVerticalFlip(a["vflip"]))
    if a.get("rotation"):
        tf.append(T.RandomRotation(a["rotation"]))
    if a.get("color_jitter"):
        cj = a["color_jitter"]
        tf.append(T.ColorJitter(cj, cj, cj))
    tf += [T.ToTensor(), T.Normalize(mean, std)]
    if a.get("random_erasing"):  # after normalisation, on the tensor
        tf.append(T.RandomErasing(p=float(a["random_erasing"]), value="random"))
    return T.Compose(tf)


def resolve_image_dir(cfg):
    d = cfg["data"].get("image_dir")
    if d and os.path.isdir(d):
        return d
    return os.path.join(cfg["data"]["root"], "DPD_Small_dataset")


class DPDDataset(Dataset):
    def __init__(self, df, image_dir, transform):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.image_dir, r.file)).convert("RGB")
        return (self.transform(img),
                torch.tensor(r.crop), torch.tensor(r.disease), torch.tensor(r.comp))
