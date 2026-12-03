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
import matplotlib.pyplot as plt

from src.custom_dataloaders import mydataloader
from src.model_prompt import PromptGuidedUNet
from src.text_prompt_utils import ORGAN_LIST, safe_name


def binary_dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """
    计算 binary Dice。

    教学点：
    这里和 evaluate_prompt.py 的逻辑保持一致：
    如果 GT 和 prediction 都为空，返回 NaN，不把它计入平均值。
    这样可以避免 empty-empty case 把结果虚高。
    """
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()

    if gt_sum == 0 and pred_sum == 0:
        return float("nan")

    if gt_sum == 0 and pred_sum > 0:
        return 0.0

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    dice = (2.0 * intersection + eps) / (pred_sum + gt_sum + eps)

    return float(dice)


def safe_nanmean(values: List[float]) -> float:
    """
    跳过 NaN 求平均。
    """
    arr = np.asarray(values, dtype=np.float32)

    if arr.size == 0:
        return float("nan")

    if np.all(np.isnan(arr)):
        return float("nan")

    return float(np.nanmean(arr))


def load_prompt_model(model_path: str, device: torch.device) -> PromptGuidedUNet:
    """
    加载已经训练好的 PromptGuidedUNet checkpoint。
    """
    print("\n🧠 正在构建 PromptGuidedUNet...")

    model = PromptGuidedUNet(
        pretrained_unet_path=None,
        freeze_backbone=False
    ).to(device)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    print(f"🔄 正在加载 prompt checkpoint: {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)

    model.eval()
    print("✅ Prompt model 加载完成。")

    return model


def save_confusion_heatmap(confusion_matrix: np.ndarray, save_path: str, title: str) -> None:
    """
    保存 prompt confusion matrix 热图。

    行：输入 prompt
    列：GT organ
    """
    organ_names = [name for _, name in ORGAN_LIST]
    plot_matrix = np.nan_to_num(confusion_matrix, nan=0.0)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(plot_matrix)

    ax.set_xticks(np.arange(len(organ_names)))
    ax.set_yticks(np.arange(len(organ_names)))

    ax.set_xticklabels(organ_names, rotation=45, ha="right")
    ax.set_yticklabels(organ_names)

    ax.set_xlabel("Ground-truth organ")
    ax.set_ylabel("Input prompt")
    ax.set_title(title)

    for i in range(plot_matrix.shape[0]):
        for j in range(plot_matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{plot_matrix[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_threshold_sensitivity(args: argparse.Namespace) -> None:
    # ==========================================
    # 1. 基础设置
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    thresholds = sorted(args.thresholds, reverse=True)

    print("========== Threshold Sensitivity Configuration ==========")
    print(f"phase       = {args.phase}")
    print(f"img_path    = {args.img_path}")
    print(f"model_path  = {args.model_path}")
    print(f"thresholds  = {thresholds}")
    print(f"max_cases   = {args.max_cases}")
    print(f"output_dir  = {args.output_dir}")
    print("=========================================================")

    # ==========================================
    # 2. 加载模型和数据
    # ==========================================
    model = load_prompt_model(args.model_path, device)

    dataset = mydataloader(
        data_path=args.img_path,
        phase=args.phase,
        transform=None
    )

    num_cases = len(dataset)
    if args.max_cases > 0:
        num_cases = min(num_cases, args.max_cases)

    print(f"\n📦 将评估 {num_cases} 个 {args.phase} cases。")

    # ==========================================
    # 3. 初始化结果容器
    # ==========================================
    # confusion_values[threshold][prompt_idx][gt_idx] = list of Dice values
    confusion_values: Dict[float, List[List[List[float]]]] = {}

    # volume_ratio_values[threshold][prompt_idx] = list of pred_voxels / gt_voxels
    volume_ratio_values: Dict[float, List[List[float]]] = {}

    for threshold in thresholds:
        confusion_values[threshold] = [
            [[] for _ in ORGAN_LIST] for _ in ORGAN_LIST
        ]

        volume_ratio_values[threshold] = [
            [] for _ in ORGAN_LIST
        ]

    # ==========================================
    # 4. 主循环
    # ==========================================
    # 教学点：
    # 为了效率，每个 image + prompt 只跑一次模型，得到 probability map。
    # 然后对同一个 probability map 应用多个 threshold。
    for case_idx in range(num_cases):
        sample = dataset[case_idx]
        img_name = dataset.image_files[case_idx]

        print(f"[{case_idx + 1}/{num_cases}] Evaluating case: {img_name}")

        image_tensor = sample["image"].float().unsqueeze(0).to(device)
        gt_multiclass = sample["label"].squeeze(0).cpu().numpy().astype(np.int16)

        for prompt_idx, (prompt_id, prompt_name) in enumerate(ORGAN_LIST):
            prompt_tensor = torch.tensor(
                [prompt_id],
                dtype=torch.long,
                device=device
            )

            with torch.no_grad():
                logits = model(image_tensor, prompt_tensor)
                probs = torch.sigmoid(logits)
                probs_np = probs[0, 0].detach().cpu().numpy()

            target_gt = (gt_multiclass == prompt_id).astype(np.uint8)
            target_gt_voxels = int(target_gt.sum())

            for threshold in thresholds:
                pred_mask = (probs_np > threshold).astype(np.uint8)

                # 计算 pred/GT volume ratio，用来判断是否 under-segmentation
                pred_voxels = int(pred_mask.sum())

                if target_gt_voxels > 0:
                    volume_ratio = pred_voxels / target_gt_voxels
                    volume_ratio_values[threshold][prompt_idx].append(volume_ratio)

                # 和每个 GT organ 都算 Dice，用来构造 confusion matrix
                for gt_idx, (gt_id, gt_name) in enumerate(ORGAN_LIST):
                    gt_binary = (gt_multiclass == gt_id).astype(np.uint8)
                    dice = binary_dice_score(pred_mask, gt_binary)

                    confusion_values[threshold][prompt_idx][gt_idx].append(dice)

    # ==========================================
    # 5. 汇总每个 threshold 的结果
    # ==========================================
    summary_rows = []

    for threshold in thresholds:
        confusion_matrix = np.zeros((len(ORGAN_LIST), len(ORGAN_LIST)), dtype=np.float32)

        for prompt_idx in range(len(ORGAN_LIST)):
            for gt_idx in range(len(ORGAN_LIST)):
                confusion_matrix[prompt_idx, gt_idx] = safe_nanmean(
                    confusion_values[threshold][prompt_idx][gt_idx]
                )

        target_dices = [
            confusion_matrix[i, i]
            for i in range(len(ORGAN_LIST))
        ]

        off_target_dices = []
        for i in range(len(ORGAN_LIST)):
            for j in range(len(ORGAN_LIST)):
                if i != j:
                    off_target_dices.append(confusion_matrix[i, j])

        mean_target_dice = safe_nanmean(target_dices)
        mean_off_target_dice = safe_nanmean(off_target_dices)
        control_gap = mean_target_dice - mean_off_target_dice

        per_organ_volume_ratio = [
            safe_nanmean(volume_ratio_values[threshold][i])
            for i in range(len(ORGAN_LIST))
        ]

        mean_volume_ratio = safe_nanmean(per_organ_volume_ratio)

        row = {
            "threshold": threshold,
            "mean_target_dice": mean_target_dice,
            "mean_off_target_dice": mean_off_target_dice,
            "control_gap": control_gap,
            "mean_pred_gt_volume_ratio": mean_volume_ratio,
        }

        for i, (_, organ_name) in enumerate(ORGAN_LIST):
            row[f"target_dice_{safe_name(organ_name)}"] = target_dices[i]
            row[f"volume_ratio_{safe_name(organ_name)}"] = per_organ_volume_ratio[i]

        summary_rows.append(row)

        # 保存每个 threshold 的 confusion matrix
        matrix_csv_path = os.path.join(
            args.output_dir,
            f"prompt_confusion_matrix_t{str(threshold).replace('.', '')}.csv"
        )

        with open(matrix_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Prompt \\ GT"] + [name for _, name in ORGAN_LIST])

            for prompt_idx, (_, prompt_name) in enumerate(ORGAN_LIST):
                writer.writerow(
                    [prompt_name] + [
                        f"{confusion_matrix[prompt_idx, gt_idx]:.6f}"
                        for gt_idx in range(len(ORGAN_LIST))
                    ]
                )

        heatmap_path = os.path.join(
            args.output_dir,
            f"prompt_confusion_matrix_t{str(threshold).replace('.', '')}.png"
        )

        save_confusion_heatmap(
            confusion_matrix=confusion_matrix,
            save_path=heatmap_path,
            title=f"Prompt Confusion Matrix, threshold={threshold}"
        )

    # ==========================================
    # 6. 保存 threshold summary
    # ==========================================
    summary_csv_path = os.path.join(args.output_dir, "threshold_sensitivity_summary.csv")

    fieldnames = list(summary_rows[0].keys())

    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in summary_rows:
            writer.writerow(row)

    # ==========================================
    # 7. 打印结果
    # ==========================================
    print("\n========== Threshold Sensitivity Results ==========")
    print(f"Phase: {args.phase}")
    print(f"Cases evaluated: {num_cases}")
    print("")

    for row in summary_rows:
        print(
            f"threshold={row['threshold']:<4} | "
            f"target Dice={row['mean_target_dice']:.4f} | "
            f"off-target Dice={row['mean_off_target_dice']:.4f} | "
            f"gap={row['control_gap']:.4f} | "
            f"pred/GT volume ratio={row['mean_pred_gt_volume_ratio']:.4f}"
        )

    print("\nSaved:")
    print(f"  {summary_csv_path}")
    print("===================================================")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Threshold sensitivity analysis for prompt-guided segmentation."
    )

    parser.add_argument(
        "--img_path",
        type=str,
        default="./data_interpolated",
        help="Path to interpolated image/mask data."
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default="./checkpoint/prompt_model_finetune/best_prompt_model_finetune.pth",
        help="Path to trained prompt model checkpoint."
    )

    parser.add_argument(
        "--phase",
        type=str,
        default="valid",
        choices=["valid", "test"],
        help="Which split to evaluate. Use valid for threshold selection."
    )

    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.4, 0.3, 0.2, 0.1],
        help="Threshold values to test."
    )

    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Maximum number of cases to evaluate. 0 means all cases."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoint/threshold_sensitivity_valid",
        help="Directory to save threshold sensitivity outputs."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_threshold_sensitivity(args)