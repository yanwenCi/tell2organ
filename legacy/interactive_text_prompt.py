import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import numpy as np
import torch
import nibabel as nib
import matplotlib.pyplot as plt

from src.custom_dataloaders import mydataloader
from src.model_prompt import PromptGuidedUNet
from src.text_prompt_utils import parse_prompt_text, safe_name


def binary_dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """
    计算 binary Dice。

    教学点：
    这里用于 demo 时给出当前 text prompt 的 target Dice。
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


def choose_slice_for_visualization(gt_mask: np.ndarray, pred_mask: np.ndarray) -> int:
    """
    自动选择一张适合展示的 slice。

    优先选择 GT target organ 面积最大的 slice。
    如果 GT 为空，就选择 prediction 面积最大的 slice。
    如果两者都为空，就选择中间 slice。
    """
    if gt_mask.ndim != 3:
        return 0

    gt_per_slice = gt_mask.sum(axis=(0, 1))
    pred_per_slice = pred_mask.sum(axis=(0, 1))

    if gt_per_slice.max() > 0:
        return int(np.argmax(gt_per_slice))

    if pred_per_slice.max() > 0:
        return int(np.argmax(pred_per_slice))

    return gt_mask.shape[2] // 2


def load_prompt_model(model_path: str, device: torch.device) -> PromptGuidedUNet:
    """
    加载已经训练好的 PromptGuidedUNet。

    教学点：
    这里 pretrained_unet_path=None 是正常的。
    因为我们马上会 load 完整的 prompt model checkpoint。
    checkpoint 里已经包含：
        backbone
        text_encoder
        film_layer
        binary_head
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


def run_single_text_prompt(args: argparse.Namespace) -> None:
    # ==========================================
    # 1. 基础设置
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ==========================================
    # 2. 解析自然语言 prompt
    # ==========================================
    # 教学点：
    # 用户输入的是文本，例如：
    #     "please segment the bladder"
    #
    # 模型实际需要的是：
    #     prompt_id = 1
    parsed = parse_prompt_text(args.prompt_text)

    print("\n========== Text Prompt Parsing ==========")
    print(f"Original prompt   : {args.prompt_text}")
    print(f"Normalized prompt : {parsed.normalized_prompt}")
    print(f"Matched text      : {parsed.matched_text}")
    print(f"Parsed organ      : {parsed.organ_name}")
    print(f"Parsed organ ID   : {parsed.organ_id}")
    print("=========================================")

    # ==========================================
    # 3. 加载模型
    # ==========================================
    model = load_prompt_model(args.model_path, device)

    # ==========================================
    # 4. 加载数据
    # ==========================================
    dataset = mydataloader(
        data_path=args.img_path,
        phase=args.phase,
        transform=None
    )

    if args.case_index < 0 or args.case_index >= len(dataset):
        raise IndexError(
            f"case_index 超出范围。当前 {args.phase} set 有 {len(dataset)} 个 cases。"
        )

    sample = dataset[args.case_index]
    img_name = dataset.image_files[args.case_index]
    case_name = img_name.replace(".nii.gz", "").replace(".nii", "")

    print(f"\n📦 当前 case: index={args.case_index}, file={img_name}")

    # image:
    # dataset 返回 shape = (1, D, H, W)
    # model 需要 shape = (Batch, Channel, D, H, W)
    image_tensor = sample["image"].float().unsqueeze(0).to(device)

    image_np = sample["image"].squeeze(0).cpu().numpy()
    gt_multiclass = sample["label"].squeeze(0).cpu().numpy().astype(np.int16)

    # ==========================================
    # 5. 执行 text-prompt inference
    # ==========================================
    prompt_tensor = torch.tensor(
        [parsed.organ_id],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        logits = model(image_tensor, prompt_tensor)
        probs = torch.sigmoid(logits)
        probs_np = probs[0, 0].detach().cpu().numpy()

    pred_mask = (probs_np > args.threshold).astype(np.uint8)
    gt_target = (gt_multiclass == parsed.organ_id).astype(np.uint8)

    target_dice = binary_dice_score(pred_mask, gt_target)

    print("\n========== Inference Result ==========")
    print(f"Threshold       : {args.threshold}")
    print(f"Pred voxels     : {int(pred_mask.sum())}")
    print(f"GT target voxels: {int(gt_target.sum())}")
    print(f"Target Dice     : {target_dice:.4f}")
    print("======================================")

    # ==========================================
    # 6. 保存 PNG 可视化
    # ==========================================
    z_slice = choose_slice_for_visualization(gt_target, pred_mask)

    img_slice = np.rot90(image_np[:, :, z_slice])
    gt_slice = np.rot90(gt_target[:, :, z_slice])
    pred_slice = np.rot90(pred_mask[:, :, z_slice])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    # Panel 1: 原图
    axes[0].imshow(img_slice, cmap="gray")
    axes[0].set_title(f"Image\n{case_name}\nSlice {z_slice}")
    axes[0].axis("off")

    # Panel 2: GT target
    axes[1].imshow(img_slice, cmap="gray")
    gt_masked = np.ma.masked_where(gt_slice == 0, gt_slice)
    axes[1].imshow(gt_masked, cmap="jet", alpha=0.45, interpolation="nearest")
    axes[1].set_title(f"GT: {parsed.organ_name}")
    axes[1].axis("off")

    # Panel 3: Prediction
    axes[2].imshow(img_slice, cmap="gray")
    pred_masked = np.ma.masked_where(pred_slice == 0, pred_slice)
    axes[2].imshow(pred_masked, cmap="jet", alpha=0.45, interpolation="nearest")
    axes[2].set_title(f"Prediction\nPrompt: '{args.prompt_text}'")
    axes[2].axis("off")

    # Panel 4: GT + prediction overlay
    axes[3].imshow(img_slice, cmap="gray")
    axes[3].imshow(gt_masked, cmap="Greens", alpha=0.40, interpolation="nearest")
    axes[3].imshow(pred_masked, cmap="Reds", alpha=0.40, interpolation="nearest")
    axes[3].set_title(f"GT + Prediction\nDice={target_dice:.3f}")
    axes[3].axis("off")

    plt.tight_layout()

    output_name = (
        f"{case_name}_text_prompt_"
        f"{safe_name(parsed.organ_name)}_"
        f"t{str(args.threshold).replace('.', '')}.png"
    )
    png_path = os.path.join(args.output_dir, output_name)

    plt.savefig(png_path, dpi=150)
    plt.close(fig)

    print(f"\n🖼️ 已保存 text prompt demo PNG: {png_path}")

    # ==========================================
    # 7. 可选保存 NIfTI
    # ==========================================
    if args.save_nifti:
        reference_img_path = os.path.join(args.img_path, img_name)
        ref_img = nib.load(reference_img_path)

        nifti_name = output_name.replace(".png", ".nii")
        nifti_path = os.path.join(args.output_dir, nifti_name)

        pred_nii = nib.Nifti1Image(
            pred_mask.astype(np.uint8),
            affine=ref_img.affine,
            header=ref_img.header
        )
        pred_nii.set_data_dtype(np.uint8)

        nib.save(pred_nii, nifti_path)

        print(f"💾 已保存 NIfTI prediction: {nifti_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive natural-language prompt demo for prompt-guided organ segmentation."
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
        default="test",
        choices=["valid", "test"],
        help="Which split to load."
    )

    parser.add_argument(
        "--case_index",
        type=int,
        default=0,
        help="Case index in the selected split."
    )

    parser.add_argument(
        "--prompt_text",
        type=str,
        required=True,
        help="Natural-language prompt, e.g. 'please segment the bladder'."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for sigmoid probability."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoint/text_prompt_demo",
        help="Directory to save demo outputs."
    )

    parser.add_argument(
        "--save_nifti",
        action="store_true",
        help="Save prediction mask as NIfTI."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_single_text_prompt(args)