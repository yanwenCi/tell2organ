import os
# 防止 OpenMP 冲突报错
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import nibabel as nib
import argparse
from monai.networks.nets import UNet
from src.custom_dataloaders import mydataloader

def run_inference(args):
    # 1. 准备环境
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on {args.phase.upper()} SET. Device: {device}")

    # 2. 根据 phase 动态决定输出目录
    folder_name = "predictions_test" if args.phase == 'test' else "predictions"
    output_dir = os.path.join(args.checkpoint, folder_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Predictions will be saved to: {output_dir}")

    # 3. 构建模型 (结构必须与训练时完全一致)
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=9,  # 9分类
        channels=(16, 32, 64, 128, 256),
        num_res_units=2,
        strides=(2, 2, 2, 2),
    ).to(device)

    # 4. 加载权重
    model_path = os.path.join(args.checkpoint, "monai_unet", "best_model.pth")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please check if you have finished training and saved a model.")
        return

    print(f"Loading checkpoint: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 5. 加载数据 (根据 args.phase 动态加载)
    ds = mydataloader(data_path=args.img_path, phase=args.phase, transform=None)
    print(f"Found {len(ds)} images in {args.phase} set.")

    # 6. 开始推理
    with torch.no_grad():
        for i in range(len(ds)):
            sample = ds[i]
            img_tensor = sample['image'].unsqueeze(0).to(device)  # (1, C, D, H, W)
            img_name = ds.image_files[i]

            # 前向传播
            logits = model(img_tensor)

            # 获取预测结果
            pred_mask = torch.argmax(logits, dim=1).detach().cpu().numpy()  # (1, D, H, W)
            pred_mask = pred_mask[0].astype(np.uint8)  # (D, H, W)

            # 7. 保存为 NIfTI
            save_name = f"pred_{img_name}"
            save_path = os.path.join(output_dir, save_name)

            nifti_img = nib.Nifti1Image(pred_mask, affine=np.eye(4))
            nib.save(nifti_img, save_path)

            print(f"[{i + 1}/{len(ds)}] Saved: {save_name}")

    print(f"\n{args.phase.capitalize()} Inference completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", type=str, default="./data_interpolated", help="Path to input data")
    parser.add_argument("--checkpoint", type=str, default="checkpoint", help="Path to checkpoint folder")
    # 新增 phase 参数，默认跑测试集
    parser.add_argument("--phase", type=str, default="test", choices=["valid", "test"], help="Which dataset to run inference on")
    args = parser.parse_args()

    run_inference(args)