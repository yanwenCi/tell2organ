import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import csv
from typing import Dict, List, Tuple

import numpy as np
import torch
import nibabel as nib
import matplotlib.pyplot as plt

from src.custom_dataloaders import mydataloader
from src.model_prompt import PromptGuidedUNet

ORGAN_LIST: List[Tuple[int, str]] = [
    (1, "Bladder"),
    (2, "Bone"),
    (3, "Obturator Internus"),
    (4, "Peripheral Zone"),
    (5, "Transition Zone"),
    (6, "Rectum"),
    (7, "Seminal Vesicle"),
    (8, "Neurovascular Bundle"),
]


def safe_name(name: str) -> str:
    """
    把器官名字转换成适合文件名 / CSV column 的格式。

    例子：
        "Peripheral Zone" -> "peripheral_zone"
        "Neurovascular Bundle" -> "neurovascular_bundle"
    """
    return name.lower().replace(" ", "_").replace("/", "_")


def binary_dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """
    计算 binary Dice。

    Args:
        pred_mask:
            模型预测的二值 mask，shape = (D, H, W) 或 (H, W, Z)
            取值是 0/1 或 False/True。

        gt_mask:
            ground-truth 二值 mask，shape 与 pred_mask 相同。

        eps:
            防止除 0 的极小数。

    Returns:
        Dice score。
    """
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    pred_sum = pred_mask.sum()
    gt_sum = gt_mask.sum()

    # GT 和 prediction 都为空：跳过，不计入平均值
    if gt_sum == 0 and pred_sum == 0:
        return float("nan")

    # GT 为空，但 prediction 非空：说明模型误报，记为 0
    if gt_sum == 0 and pred_sum > 0:
        return 0.0

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    dice = (2.0 * intersection + eps) / (pred_sum + gt_sum + eps)

    return float(dice)


def safe_nanmean(values: List[float]) -> float:
    """
    对一组数求平均，但跳过 NaN。

    """
    arr = np.asarray(values, dtype=np.float32)

    if arr.size == 0:
        return float("nan")

    if np.all(np.isnan(arr)):
        return float("nan")

    return float(np.nanmean(arr))


def choose_visual_slice(gt_multiclass: np.ndarray) -> int:
    """
    自动选择一个适合可视化的 slice。

    当前数据经过预处理后通常是：
        (192, 192, 48)

    所以第 3 个维度，即 axis=2，通常是 slice 方向。

    这里选择 foreground voxel 最多的那一层，而不是简单选择中间层。
    这样图里更容易看到器官。
    """
    if gt_multiclass.ndim != 3:
        return 0

    foreground = gt_multiclass > 0

    # 沿着前两个空间维度求和，得到每个 z slice 的前景面积
    foreground_per_slice = foreground.sum(axis=(0, 1))

    if foreground_per_slice.max() == 0:
        return gt_multiclass.shape[2] // 2

    return int(np.argmax(foreground_per_slice))


def load_prompt_model(args: argparse.Namespace, device: torch.device) -> PromptGuidedUNet:
    """
    加载训练好的 prompt-guided model。
    """
    print("\n🧠 正在构建 PromptGuidedUNet...")

    model = PromptGuidedUNet(
        pretrained_unet_path=None,
        freeze_backbone=False
    ).to(device)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(
            f"找不到 prompt model checkpoint: {args.model_path}\n"
            f"请确认你已经完成 train_prompt.py，并且 best model 已保存。"
        )

    print(f"🔄 正在加载 prompt model checkpoint: {args.model_path}")
    state_dict = torch.load(args.model_path, map_location=device)

    # strict=True 表示 checkpoint 必须和当前模型结构完全匹配。
    # 如果这里报错，通常说明 model_prompt.py 和训练时的结构不一致。
    model.load_state_dict(state_dict, strict=True)

    model.eval()
    print("✅ Prompt model 加载完成。")

    return model


def run_prompt_inference(
    model: PromptGuidedUNet,
    image_tensor: torch.Tensor,
    prompt_id: int,
    threshold: float,
    device: torch.device,
) -> np.ndarray:
    """
    对单个 image 和单个 prompt 做推理。

    Args:
        model:
            训练好的 PromptGuidedUNet。

        image_tensor:
            shape = (1, 1, D, H, W)
            这里 batch size 固定为 1。

        prompt_id:
            当前要求分割的器官 ID。
            例如 1 = Bladder, 6 = Rectum。

        threshold:
            sigmoid 概率大于 threshold 的 voxel 被判为 foreground。

    Returns:
        pred_binary:
            二值预测 mask，shape = (D, H, W) 或 (H, W, Z)
    """

    # 构造 prompt tensor
    # shape = (1,)
    prompt_tensor = torch.tensor(
        [prompt_id],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        # 模型输出 raw logits，shape = (1, 1, D, H, W)
        logits = model(image_tensor, prompt_tensor)

        # logit -> probability
        probs = torch.sigmoid(logits)

        # 取出 batch 和 channel 维度，变成 3D mask
        probs_np = probs[0, 0].detach().cpu().numpy()

        # probability -> binary mask
        pred_binary = (probs_np > threshold).astype(np.uint8)

    return pred_binary


def save_prediction_nifti(
    pred_mask: np.ndarray,
    reference_img_path: str,
    save_path: str,
) -> None:
    """
    保存预测 mask 为 NIfTI 文件。

    """
    ref_img = nib.load(reference_img_path)
    header = ref_img.header.copy()

    nifti_img = nib.Nifti1Image(
        pred_mask.astype(np.uint8),
        affine=ref_img.affine,
        header=header
    )
    nifti_img.set_data_dtype(np.uint8)

    nib.save(nifti_img, save_path)


def save_qualitative_png(
    image_np: np.ndarray,
    gt_multiclass: np.ndarray,
    pred_masks: Dict[int, np.ndarray],
    case_name: str,
    save_path: str,
) -> None:
    """
    保存 qualitative visualization。

    每个 case 保存一张图：
        Panel 1: 原图
        Panel 2: Ground Truth multi-class mask overlay
        Panel 3-10: 8 个 prompt 对应的 prediction mask overlay

    """
    z_slice = choose_visual_slice(gt_multiclass)

    img_slice = image_np[:, :, z_slice]
    gt_slice = gt_multiclass[:, :, z_slice]

    # 为了视觉方向更接近之前 visualize.py，旋转 90 度
    img_slice = np.rot90(img_slice)
    gt_slice = np.rot90(gt_slice)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    # Panel 1: 原图
    axes[0].imshow(img_slice, cmap="gray")
    axes[0].set_title(f"Image\n{case_name}\nSlice {z_slice}")
    axes[0].axis("off")

    # Panel 2: GT overlay
    axes[1].imshow(img_slice, cmap="gray")
    gt_masked = np.ma.masked_where(gt_slice == 0, gt_slice)
    axes[1].imshow(gt_masked, cmap="jet", alpha=0.45, interpolation="nearest")
    axes[1].set_title("Ground Truth\nAll organs")
    axes[1].axis("off")

    # Panel 3-10: 每个 prompt 的预测结果
    for idx, (organ_id, organ_name) in enumerate(ORGAN_LIST):
        ax = axes[idx + 2]

        pred_slice = pred_masks[organ_id][:, :, z_slice]
        pred_slice = np.rot90(pred_slice)

        ax.imshow(img_slice, cmap="gray")
        pred_masked = np.ma.masked_where(pred_slice == 0, pred_slice)
        ax.imshow(pred_masked, cmap="jet", alpha=0.45, interpolation="nearest")

        ax.set_title(f"Prompt: {organ_name}")
        ax.axis("off")

    # 如果 3x4 里还有空 panel，把它隐藏
    for j in range(len(ORGAN_LIST) + 2, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_confusion_heatmap(
    confusion_matrix: np.ndarray,
    save_path: str,
) -> None:
    """
    保存 prompt confusion matrix 的热图。

    行：
        输入 prompt

    列：
        用来比较的 GT organ

    理想结果：
        对角线高，非对角线低。
    """
    organ_names = [name for _, name in ORGAN_LIST]

    # NaN 用 0 显示，避免 matplotlib 报错
    plot_matrix = np.nan_to_num(confusion_matrix, nan=0.0)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(plot_matrix)

    ax.set_xticks(np.arange(len(organ_names)))
    ax.set_yticks(np.arange(len(organ_names)))

    ax.set_xticklabels(organ_names, rotation=45, ha="right")
    ax.set_yticklabels(organ_names)

    ax.set_xlabel("Ground-truth organ")
    ax.set_ylabel("Input prompt")
    ax.set_title("Prompt Confusion Matrix\nDice(prediction, GT organ)")

    # 在每个格子里写数值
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


def evaluate(args: argparse.Namespace) -> None:
    # ==========================================
    # 1. 基础设置
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")

    if args.output_dir is None:
        output_dir = os.path.join(args.checkpoint, f"prompt_eval_{args.phase}")
    else:
        output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    nifti_dir = os.path.join(output_dir, "nifti_predictions")
    png_dir = os.path.join(output_dir, "qualitative_png")

    if args.save_nifti:
        os.makedirs(nifti_dir, exist_ok=True)

    if args.save_png:
        os.makedirs(png_dir, exist_ok=True)

    print("========== Prompt Evaluation Configuration ==========")
    print(f"phase          = {args.phase}")
    print(f"img_path       = {args.img_path}")
    print(f"model_path     = {args.model_path}")
    print(f"threshold      = {args.threshold}")
    print(f"max_cases      = {args.max_cases}")
    print(f"save_nifti     = {args.save_nifti}")
    print(f"save_png       = {args.save_png}")
    print(f"output_dir     = {output_dir}")
    print("====================================================")

    # ==========================================
    # 2. 加载模型
    # ==========================================
    model = load_prompt_model(args, device)

    # ==========================================
    # 3. 加载数据
    # ==========================================
    # 教学点：
    # 这里直接使用 mydataloader，不再使用 PromptDatasetWrapper。
    #
    # 原因：
    # evaluation 时我们不想随机抽 prompt。
    # 我们要对同一张 image 固定循环 8 个 prompt。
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
    # 4. 准备结果容器
    # ==========================================
    # confusion_values[prompt_idx][gt_idx] 是一个 list，
    # 里面存放所有 case 的 Dice。
    confusion_values: List[List[List[float]]] = [
        [[] for _ in ORGAN_LIST] for _ in ORGAN_LIST
    ]

    per_case_rows: List[Dict[str, object]] = []

    dice_columns = [
        f"dice_vs_{safe_name(organ_name)}"
        for _, organ_name in ORGAN_LIST
    ]

    # ==========================================
    # 5. 主评估循环
    # ==========================================
    for case_idx in range(num_cases):
        sample = dataset[case_idx]

        img_name = dataset.image_files[case_idx]
        case_name = img_name.replace(".nii.gz", "").replace(".nii", "")

        print(f"\n[{case_idx + 1}/{num_cases}] Evaluating case: {img_name}")

        # image shape from dataset:
        #     (1, D, H, W)
        #
        # model input needs:
        #     (Batch, Channel, D, H, W)
        image_tensor = sample["image"].float().unsqueeze(0).to(device)

        # 用于 visualization 的 numpy image
        image_np = sample["image"].squeeze(0).cpu().numpy()

        # ground-truth multiclass label:
        #     (1, D, H, W) -> (D, H, W)
        gt_multiclass = sample["label"].squeeze(0).cpu().numpy().astype(np.int16)

        # 原图路径，用于保存 NIfTI 时保留 affine/header
        reference_img_path = os.path.join(args.img_path, img_name)

        # 这个 dict 用来保存当前 case 的 8 个 prompt prediction，
        # 后面用于生成 qualitative PNG。
        pred_masks_for_vis: Dict[int, np.ndarray] = {}

        # 对同一个 image 依次输入 8 个 prompt
        for prompt_idx, (prompt_id, prompt_name) in enumerate(ORGAN_LIST):
            # Step 1:
            # image + prompt_id -> binary prediction
            pred_mask = run_prompt_inference(
                model=model,
                image_tensor=image_tensor,
                prompt_id=prompt_id,
                threshold=args.threshold,
                device=device
            )

            pred_masks_for_vis[prompt_id] = pred_mask

            # 当前 prompt 对应的目标 GT
            target_gt_mask = (gt_multiclass == prompt_id).astype(np.uint8)

            # Step 2:
            # 和每一个 GT organ 都算 Dice
            #
            # 这样才能构建 prompt confusion matrix：
            #     row = prompt organ
            #     col = GT organ
            row: Dict[str, object] = {
                "case_index": case_idx,
                "case_id": case_name,
                "prompt_id": prompt_id,
                "prompt_name": prompt_name,
                "pred_voxels": int(pred_mask.sum()),
                "target_gt_voxels": int(target_gt_mask.sum()),
            }

            target_dice = float("nan")
            off_target_dices: List[float] = []

            for gt_idx, (gt_id, gt_name) in enumerate(ORGAN_LIST):
                gt_binary = (gt_multiclass == gt_id).astype(np.uint8)

                dice = binary_dice_score(pred_mask, gt_binary)

                # 存到 confusion matrix 的原始 list 中
                confusion_values[prompt_idx][gt_idx].append(dice)

                column_name = f"dice_vs_{safe_name(gt_name)}"
                row[column_name] = dice

                if gt_id == prompt_id:
                    target_dice = dice
                else:
                    off_target_dices.append(dice)

            row["target_dice"] = target_dice
            row["off_target_mean_dice"] = safe_nanmean(off_target_dices)

            per_case_rows.append(row)

            # Step 3:
            # 可选：保存每个 prompt 的 NIfTI prediction
            if args.save_nifti:
                pred_file_name = (
                    f"{case_name}_prompt_{prompt_id}_{safe_name(prompt_name)}.nii"
                )
                pred_save_path = os.path.join(nifti_dir, pred_file_name)

                save_prediction_nifti(
                    pred_mask=pred_mask,
                    reference_img_path=reference_img_path,
                    save_path=pred_save_path
                )

        # Step 4:
        # 可选：保存 qualitative visualization
        if args.save_png and case_idx < args.num_vis_cases:
            png_save_path = os.path.join(
                png_dir,
                f"{case_name}_multi_prompt.png"
            )

            save_qualitative_png(
                image_np=image_np,
                gt_multiclass=gt_multiclass,
                pred_masks=pred_masks_for_vis,
                case_name=case_name,
                save_path=png_save_path
            )

            print(f"  🖼️ Saved qualitative PNG: {png_save_path}")

    # ==========================================
    # 6. 汇总 confusion matrix
    # ==========================================
    confusion_matrix = np.zeros((len(ORGAN_LIST), len(ORGAN_LIST)), dtype=np.float32)

    for prompt_idx in range(len(ORGAN_LIST)):
        for gt_idx in range(len(ORGAN_LIST)):
            confusion_matrix[prompt_idx, gt_idx] = safe_nanmean(
                confusion_values[prompt_idx][gt_idx]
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

    # ==========================================
    # 7. 保存 per-case CSV
    # ==========================================
    per_case_csv_path = os.path.join(output_dir, "per_case_prompt_metrics.csv")

    fieldnames = [
        "case_index",
        "case_id",
        "prompt_id",
        "prompt_name",
        "target_dice",
        "off_target_mean_dice",
        "pred_voxels",
        "target_gt_voxels",
    ] + dice_columns

    with open(per_case_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in per_case_rows:
            writer.writerow(row)

    # ==========================================
    # 8. 保存 confusion matrix CSV
    # ==========================================
    confusion_csv_path = os.path.join(output_dir, "prompt_confusion_matrix.csv")

    with open(confusion_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        header = ["Prompt \\ GT"] + [name for _, name in ORGAN_LIST]
        writer.writerow(header)

        for prompt_idx, (_, prompt_name) in enumerate(ORGAN_LIST):
            writer.writerow(
                [prompt_name] + [
                    f"{confusion_matrix[prompt_idx, gt_idx]:.6f}"
                    for gt_idx in range(len(ORGAN_LIST))
                ]
            )

    # ==========================================
    # 9. 保存 summary CSV
    # ==========================================
    summary_csv_path = os.path.join(output_dir, "summary_metrics.csv")

    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["metric", "value"])
        writer.writerow(["mean_target_dice", f"{mean_target_dice:.6f}"])
        writer.writerow(["mean_off_target_dice", f"{mean_off_target_dice:.6f}"])

        writer.writerow([])
        writer.writerow(["per_organ_target_dice", ""])

        for idx, (_, organ_name) in enumerate(ORGAN_LIST):
            writer.writerow([
                f"target_dice_{safe_name(organ_name)}",
                f"{confusion_matrix[idx, idx]:.6f}"
            ])

    # ==========================================
    # 10. 保存 confusion matrix heatmap
    # ==========================================
    heatmap_path = os.path.join(output_dir, "prompt_confusion_matrix.png")
    save_confusion_heatmap(confusion_matrix, heatmap_path)

    # ==========================================
    # 11. 打印最终结果
    # ==========================================
    print("\n========== Prompt Evaluation Results ==========")
    print(f"Phase: {args.phase}")
    print(f"Cases evaluated: {num_cases}")
    print(f"Mean Target Dice: {mean_target_dice:.4f}")
    print(f"Mean Off-target Dice: {mean_off_target_dice:.4f}")

    print("\n-------- Per-organ Target Dice --------")
    for idx, (_, organ_name) in enumerate(ORGAN_LIST):
        print(f"{organ_name:<24s}: {confusion_matrix[idx, idx]:.4f}")
    print("--------------------------------------")

    print("\nSaved files:")
    print(f"  Per-case metrics:      {per_case_csv_path}")
    print(f"  Confusion matrix CSV:  {confusion_csv_path}")
    print(f"  Summary metrics:       {summary_csv_path}")
    print(f"  Confusion heatmap:     {heatmap_path}")

    if args.save_png:
        print(f"  Qualitative PNG dir:   {png_dir}")

    if args.save_nifti:
        print(f"  NIfTI prediction dir:  {nifti_dir}")

    print("================================================")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prompt-guided segmentation evaluation: target Dice, off-target Dice, and prompt confusion matrix."
    )

    parser.add_argument(
        "--img_path",
        type=str,
        default="./data_interpolated",
        help="Path to interpolated images and masks."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoint",
        help="Checkpoint root directory."
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default="./checkpoint/prompt_model_finetune/best_prompt_model_finetune.pth",
        help="Path to trained prompt-guided model checkpoint."
    )

    parser.add_argument(
        "--phase",
        type=str,
        default="valid",
        choices=["valid", "test"],
        help="Which dataset split to evaluate."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for converting sigmoid probability to binary mask."
    )

    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Maximum number of cases to evaluate. 0 means evaluate all cases."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory. If None, use checkpoint/prompt_eval_<phase>."
    )

    parser.add_argument(
        "--save_nifti",
        action="store_true",
        help="Save prompt-specific binary prediction masks as NIfTI files."
    )

    parser.add_argument(
        "--save_png",
        action="store_true",
        help="Save qualitative multi-prompt PNG visualizations."
    )

    parser.add_argument(
        "--num_vis_cases",
        type=int,
        default=3,
        help="Number of cases to save qualitative PNG visualizations for."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)