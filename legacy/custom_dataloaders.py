"""
Simple NIfTI dataset demo for 3D image segmentation with MONAI transforms.

- Reads image / mask pairs from a folder.
- Splits data into train / valid / test by simple index split.
- Applies MONAI dictionary-style transforms (same random transform for image & label).
"""

import os
from typing import Optional, Dict, Any, List

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    RandFlipd,
    RandAffined,
    NormalizeIntensityd,
)
import random

def load_nifti_file(path: str, add_channel_axis: bool = True) -> np.ndarray:
    """
    Load a NIfTI file and return the data as a NumPy array.

    Args:
        path: Path to the NIfTI file.
        add_channel_axis: If True, add a leading channel dimension (C, D, H, W).

    Returns:
        3D or 4D NumPy array.
    """
    data = nib.load(path).get_fdata().astype(np.float32)
    if add_channel_axis:
        # (D, H, W) -> (1, D, H, W)
        data = np.expand_dims(data, axis=0)
    return data


def save_nifti_file(data: np.ndarray, path: str) -> None:
    """
    Save a NumPy array as a NIfTI file.

    Args:
        data: Numpy array with shape (D, H, W) or (C, D, H, W).
        path: Output file path.
    """
    # If channel-first, take first channel for saving.
    if data.ndim == 4:
        data_to_save = data[0]
    else:
        data_to_save = data

    nii = nib.Nifti1Image(data_to_save, affine=np.eye(4))
    nib.save(nii, path)


def get_train_transforms() -> Compose:
    """
    Build MONAI dictionary-style transforms for training.

    These transforms expect a dict with keys "image" and "label",
    each mapped to a torch.Tensor or NumPy array (C, D, H, W).
    """
    train_transforms = Compose([
        # We already load with channel-first, but this is harmless and explicit
        # EnsureChannelFirstd(keys=["image", "label"]),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandAffined(
            keys=["image", "label"],
            prob=0.5,
            rotate_range=(0.1, 0.1, 0.1),
            translate_range=(5, 5, 5),
            mode=("bilinear", "nearest"),  # image, label
        ),
    ])
    return train_transforms


class mydataloader(Dataset):
    """
    Simple NIfTI dataset for 3D image segmentation.

    Folder structure assumption:
        data_path/
            patient_001_img.nii
            patient_001_mask.nii
            patient_002_img.nii
            patient_002_mask.nii
            ...

    We select all files that contain 'img.nii' as image files, and
    assume the corresponding mask uses the same name with 'mask.nii'.
    """

    def __init__(
        self,
        data_path: str,
        phase: str = "train",
        transform: Optional[Compose] = None,
        train_ratio: float = 0.8,
        valid_ratio: float = 0.1,
    ) -> None:
        """
        Args:
            data_path: Folder containing the NIfTI files.
            phase: One of {"train", "valid", "test"}.
            transform: MONAI Compose of dictionary transforms, or None.
            train_ratio: Fraction of data used for training.
            valid_ratio: Fraction of data used for validation.
        """
        super().__init__()
        self.data_path = data_path
        self.phase = phase
        self.transform = transform

        # Collect all image files
        all_files = sorted(f for f in os.listdir(data_path) if "img.nii" in f)
        n_total = len(all_files)
        n_train = int(n_total * train_ratio)
        n_valid = int(n_total * valid_ratio)

        if phase == "train":
            self.image_files = all_files[:n_train]
        elif phase == "valid":
            self.image_files = all_files[n_train:n_train + n_valid]
        else:  # "test"
            self.image_files = all_files[n_train + n_valid:]

        print(
            f"[{phase}] Found {len(self.image_files)} image files "
            f"out of {n_total} in '{data_path}'"
        )

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Any:
        """
        Load image & mask, apply optional transforms, and return tensors.

        Returns:
            image: torch.Tensor, shape (C, D, H, W), float32
            label: torch.Tensor, shape (1, D, H, W), int64 (class indices 0..8)
        """
        img_name = self.image_files[idx]
        img_path = os.path.join(self.data_path, img_name)

        # Derive mask file path from image file name
        mask_name = img_name.replace("img.nii", "mask.nii")
        mask_path = os.path.join(self.data_path, mask_name)

        # Load as NumPy (C, D, H, W)
        image_np = load_nifti_file(img_path, add_channel_axis=True)
        mask_np = load_nifti_file(mask_path, add_channel_axis=True)

        # Convert to tensors
        image = torch.from_numpy(image_np)          # float32
        label = torch.from_numpy(mask_np).long()    # here we treat mask as class indices

        sample: Dict[str, torch.Tensor] = {
            "image": image,
            "label": label,
        }

        # Apply MONAI transforms (if any)
        if self.transform is not None:
            sample = self.transform(sample)

        return sample


# Step 7.2 Text-Guided
class PromptDatasetWrapper(Dataset):
    """
    Dataset Wrapper for Text-Guided Segmentation.
    把上面 `mydataloader` 传进来，自动把多分类 Label 变成单分类 Binary Mask
    """
    def __init__(self, base_dataset: Dataset) -> None:
        super().__init__()
        # 内部挂载基础数据集 (完全复用它的读取逻辑和数据增强)
        self.base_dataset = base_dataset

        # 定义器官列表 (必须和训练时定义的 class index 完全对应)
        self.organ_list = [
            (1, "Bladder"),
            (2, "Bone"),
            (3, "Obturator Internus"),
            (4, "Peripheral Zone"),
            (5, "Transition Zone"),
            (6, "Rectum"),
            (7, "Seminal Vesicle"),
            (8, "Neurovascular Bundle")
        ]

    def __len__(self) -> int:
        # 长度完全跟随基础数据集
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Any:
        # 1. 直接从基础数据集获取数据 (这一步已经包含了所有的读取和 transform)
        sample = self.base_dataset[idx]

        image = sample["image"]
        label_multiclass = sample["label"]

        # 2. 核心：随机抽取一个 Prompt
        target_id, target_name = random.choice(self.organ_list)

        # 3. 生成 Binary Mask
        binary_mask = (label_multiclass == target_id).float()

        # 4. 返回包含 prompt 信息的全新字典供模型使用
        return {
            "image": image,                                # (1, D, H, W) 原图
            "label": binary_mask,                          # (1, D, H, W) 仅包含选中器官的二值掩码
            "prompt_id": torch.tensor(target_id).long(),   # (1,) 给文本编码器的 ID
            "prompt_text": target_name,                    # 日志的文本
            "original_multiclass": label_multiclass
        }