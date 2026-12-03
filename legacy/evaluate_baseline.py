import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse
import csv
from typing import Dict, List

import numpy as np
import torch
from monai.networks.nets import UNet

from src.custom_dataloaders import mydataloader
from src.text_prompt_utils import ORGAN_LIST, safe_name


# Binary Dice
def binary_dice_score(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    eps: float = 1e-6
) -> float:
    """
    计算单个器官的 binary Dice。

    Args:
        pred_mask:
            当前器官的预测 binary mask。
            shape = (D, H, W)
            取值为 0 或 1。

        gt_mask:
            当前器官的 ground-truth binary mask。
            shape 与 pred_mask 相同。

        eps:
            防止除 0。

    Returns:
        Dice score。

    教学点：
    Baseline 原本输出的是 9-class mask。

    例如当前评估 Bladder，organ_id = 1：

        pred_binary = (pred_multiclass == 1)
        gt_binary   = (gt_multiclass == 1)

    然后再计算两张 binary mask 的 Dice。

    Empty-mask 处理方式与 evaluate_prompt.py 保持一致：

    1. GT 和 prediction 都为空：
       返回 NaN，后面计算平均值时跳过。

    2. GT 为空，但 prediction 非空：
       说明模型产生了 false positive，Dice 记为 0。

    3. GT 非空、prediction 为空：
       根据 Dice 公式得到接近 0。
    """

    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()

    if gt_sum == 0 and pred_sum == 0:
        return float("nan")

    # GT 没有该器官，但模型错误预测出了 foreground。
    if gt_sum == 0 and pred_sum > 0:
        return 0.0

    intersection = np.logical_and(pred_mask, gt_mask).sum()

    dice = (
        2.0 * intersection + eps
    ) / (
        pred_sum + gt_sum + eps
    )

    return float(dice)


def safe_nanmean(values: List[float]) -> float:
    """
    忽略 NaN 后计算平均值。
    """

    arr = np.asarray(values, dtype=np.float64)

    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")

    return float(np.nanmean(arr))


def safe_nanstd(values: List[float]) -> float:
    """
    忽略 NaN 后计算标准差。

    教学点：
    这里使用 ddof=1，计算 sample standard deviation。
    这是论文中报告 case-level mean ± std 时常用的定义。
    """

    arr = np.asarray(values, dtype=np.float64)
    valid_arr = arr[~np.isnan(arr)]

    # 至少需要两个有效 case 才能计算 sample std。
    if valid_arr.size < 2:
        return float("nan")

    return float(np.std(valid_arr, ddof=1))


# Baseline model
def build_baseline_model(device: torch.device) -> UNet:
    """
    构建与 baseline 训练时完全相同的 MONAI 3D U-Net。

    教学点：
    模型结构必须与 scripts/main.py 训练时一致，
    否则 checkpoint 无法正确加载。
    """

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=9,
        channels=(16, 32, 64, 128, 256),
        num_res_units=2,
        strides=(2, 2, 2, 2),
    ).to(device)

    return model


def load_baseline_model(
    model_path: str,
    device: torch.device
) -> UNet:
    """
    加载训练好的 baseline U-Net checkpoint。
    """

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"找不到 baseline checkpoint: {model_path}\n"
            f"请确认 checkpoint/monai_unet/best_model.pth 存在。"
        )

    print("\n🧠 正在构建 baseline 9-class U-Net...")
    model = build_baseline_model(device)

    print(f"🔄 正在加载 baseline checkpoint: {model_path}")
    state_dict = torch.load(model_path, map_location=device)

    # strict=True：
    # checkpoint 参数名称和 shape 必须与当前模型完全一致。
    model.load_state_dict(state_dict, strict=True)

    model.eval()
    print("✅ Baseline model 加载完成。")

    return model


# Baseline evaluation
def evaluate_baseline(args: argparse.Namespace) -> None:
    # 1. 基础设置
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"🚀 使用设备: {device}")

    if args.output_dir is None:
        output_dir = os.path.join(
            "checkpoint",
            f"baseline_eval_{args.phase}"
        )
    else:
        output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    print("========== Baseline Evaluation Configuration ==========")
    print(f"phase       = {args.phase}")
    print(f"img_path    = {args.img_path}")
    print(f"model_path  = {args.model_path}")
    print(f"max_cases   = {args.max_cases}")
    print(f"output_dir  = {output_dir}")
    print("=======================================================")

    # 2. 加载 baseline 模型
    model = load_baseline_model(
        model_path=args.model_path,
        device=device
    )

    # 3. 加载 valid 或 test dataset
    dataset = mydataloader(
        data_path=args.img_path,
        phase=args.phase,
        transform=None
    )

    num_cases = len(dataset)

    if args.max_cases > 0:
        num_cases = min(num_cases, args.max_cases)

    print(f"\n📦 将评估 {num_cases} 个 {args.phase} cases。")

    # 4. 准备 metric 容器
    # 每个 organ 都保存所有 case 的 Dice。
    #
    # 例如：
    # organ_dice_values[1] 保存全部 Bladder Dice。
    organ_dice_values: Dict[int, List[float]] = {
        organ_id: []
        for organ_id, _ in ORGAN_LIST
    }

    # 保存每个 case 的详细结果。
    per_case_rows: List[Dict[str, object]] = []

    # 5. 主评估循环
    with torch.no_grad():
        for case_idx in range(num_cases):
            sample = dataset[case_idx]

            img_name = dataset.image_files[case_idx]
            case_name = (
                img_name
                .replace(".nii.gz", "")
                .replace(".nii", "")
            )

            print(
                f"[{case_idx + 1}/{num_cases}] "
                f"Evaluating case: {img_name}"
            )

            # Dataset 返回：
            # image shape = (Channel, D, H, W)
            #
            # Model 需要：
            # image shape = (Batch, Channel, D, H, W)
            image_tensor = (
                sample["image"]
                .float()
                .unsqueeze(0)
                .to(device)
            )

            # GT multiclass mask:
            # (1, D, H, W) -> (D, H, W)
            gt_multiclass = (
                sample["label"]
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(np.int16)
            )

            # ==========================================
            # 5.1 Baseline forward pass
            # ==========================================
            # logits shape:
            #     (1, 9, D, H, W)
            logits = model(image_tensor)

            # argmax 沿 class/channel 维度选择概率最高的类别。
            #
            # 输出：
            #     (1, D, H, W) -> (D, H, W)
            pred_multiclass = (
                torch.argmax(logits, dim=1)[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.int16)
            )

            if pred_multiclass.shape != gt_multiclass.shape:
                raise RuntimeError(
                    "Prediction 和 GT shape 不一致：\n"
                    f"prediction = {pred_multiclass.shape}\n"
                    f"GT         = {gt_multiclass.shape}"
                )

            row: Dict[str, object] = {
                "case_index": case_idx,
                "case_id": case_name,
            }

            current_case_dices: List[float] = []

            # ==========================================
            # 5.2 计算 8 个 foreground organs 的 Dice
            # ==========================================
            for organ_id, organ_name in ORGAN_LIST:
                # 把 9-class prediction 转成当前 organ 的 binary mask。
                pred_binary = (
                    pred_multiclass == organ_id
                ).astype(np.uint8)

                gt_binary = (
                    gt_multiclass == organ_id
                ).astype(np.uint8)

                dice = binary_dice_score(
                    pred_mask=pred_binary,
                    gt_mask=gt_binary
                )

                organ_dice_values[organ_id].append(dice)
                current_case_dices.append(dice)

                row[
                    f"dice_{safe_name(organ_name)}"
                ] = dice

            # 当前 case 的 foreground mean Dice。
            row["mean_foreground_dice"] = safe_nanmean(
                current_case_dices
            )

            per_case_rows.append(row)

    # ==========================================
    # 6. 汇总 per-organ mean ± std
    # ==========================================
    per_organ_rows: List[Dict[str, object]] = []
    per_organ_means: List[float] = []

    print("\n========== Baseline Evaluation Results ==========")
    print(f"Phase: {args.phase}")
    print(f"Cases evaluated: {num_cases}")
    print("")
    print("-------- Per-organ Dice: mean ± std --------")

    for organ_id, organ_name in ORGAN_LIST:
        values = organ_dice_values[organ_id]

        mean_dice = safe_nanmean(values)
        std_dice = safe_nanstd(values)

        valid_count = int(
            np.sum(
                ~np.isnan(
                    np.asarray(values, dtype=np.float64)
                )
            )
        )

        per_organ_means.append(mean_dice)

        per_organ_rows.append({
            "organ_id": organ_id,
            "organ_name": organ_name,
            "mean_dice": mean_dice,
            "std_dice": std_dice,
            "n_evaluated_cases": valid_count,
        })

        print(
            f"{organ_name:<24s}: "
            f"{mean_dice:.4f} ± {std_dice:.4f} "
            f"(n={valid_count})"
        )

    # Macro mean：
    # 先计算每个器官的平均 Dice，
    # 再对 8 个器官取平均。
    #
    # 这个定义与 prompt evaluation 的 Mean Target Dice 对齐。
    macro_foreground_mean = safe_nanmean(per_organ_means)

    case_mean_values = [
        float(row["mean_foreground_dice"])
        for row in per_case_rows
    ]

    mean_case_foreground_dice = safe_nanmean(
        case_mean_values
    )
    std_case_foreground_dice = safe_nanstd(
        case_mean_values
    )

    print("---------------------------------------------")
    print(
        f"Macro Foreground Mean Dice: "
        f"{macro_foreground_mean:.4f}"
    )
    print(
        f"Case-level Foreground Dice: "
        f"{mean_case_foreground_dice:.4f} "
        f"± {std_case_foreground_dice:.4f}"
    )
    print("================================================")

    # ==========================================
    # 7. 保存 per-case CSV
    # ==========================================
    per_case_csv_path = os.path.join(
        output_dir,
        "per_case_baseline_metrics.csv"
    )

    per_case_fieldnames = [
        "case_index",
        "case_id",
    ] + [
        f"dice_{safe_name(organ_name)}"
        for _, organ_name in ORGAN_LIST
    ] + [
        "mean_foreground_dice"
    ]

    with open(
        per_case_csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=per_case_fieldnames
        )

        writer.writeheader()
        writer.writerows(per_case_rows)

    # ==========================================
    # 8. 保存 per-organ mean ± std CSV
    # ==========================================
    per_organ_csv_path = os.path.join(
        output_dir,
        "per_organ_baseline_metrics.csv"
    )

    with open(
        per_organ_csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "organ_id",
                "organ_name",
                "mean_dice",
                "std_dice",
                "n_evaluated_cases",
            ]
        )

        writer.writeheader()
        writer.writerows(per_organ_rows)

    # ==========================================
    # 9. 保存 overall summary CSV
    # ==========================================
    summary_csv_path = os.path.join(
        output_dir,
        "summary_baseline_metrics.csv"
    )

    with open(
        summary_csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)

        writer.writerow(["metric", "value"])
        writer.writerow(["phase", args.phase])
        writer.writerow(["num_cases", num_cases])
        writer.writerow([
            "macro_foreground_mean_dice",
            f"{macro_foreground_mean:.6f}"
        ])
        writer.writerow([
            "mean_case_foreground_dice",
            f"{mean_case_foreground_dice:.6f}"
        ])
        writer.writerow([
            "std_case_foreground_dice",
            f"{std_case_foreground_dice:.6f}"
        ])

    print("\nSaved files:")
    print(f"  Per-case metrics:  {per_case_csv_path}")
    print(f"  Per-organ metrics: {per_organ_csv_path}")
    print(f"  Summary metrics:   {summary_csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the baseline 9-class MONAI U-Net "
            "using hard per-organ Dice."
        )
    )

    parser.add_argument(
        "--img_path",
        type=str,
        default="./data_interpolated",
        help="Path to interpolated image and mask data."
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default="./checkpoint/monai_unet/best_model.pth",
        help="Path to the trained baseline U-Net checkpoint."
    )

    parser.add_argument(
        "--phase",
        type=str,
        default="test",
        choices=["valid", "test"],
        help="Dataset split to evaluate."
    )

    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Maximum number of cases. 0 means all cases."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Output directory. "
            "Default: checkpoint/baseline_eval_<phase>"
        )
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_baseline(args)