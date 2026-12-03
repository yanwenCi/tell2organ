import os
import re
import argparse
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

# 防止 OpenMP 冲突报错
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def plot_inference_results(data_dir, pred_dir, output_dir):
    """
    可视化 NIfTI 医疗图像的结果对比 (原图 vs 真实标签 vs 预测结果)
    """
    os.makedirs(output_dir, exist_ok=True)
    pred_files = [f for f in os.listdir(pred_dir) if f.startswith("pred_") and f.endswith(".nii")]

    if len(pred_files) == 0:
        print(f"Warning: No prediction files found in '{pred_dir}'.")
        print("Please run inference first!")
        return
    else:
        print(f"Generating visualization images for {len(pred_files)} files...")

    for pred_file in pred_files:
        original_name = pred_file.replace("pred_", "")
        mask_name = original_name.replace("img.nii", "mask.nii")

        img_path = os.path.join(data_dir, original_name)
        mask_path = os.path.join(data_dir, mask_name)
        pred_path = os.path.join(pred_dir, pred_file)

        if not os.path.exists(img_path):
            print(f"Skipping {original_name}: Image file not found.")
            continue

        # 加载数据
        img_data = nib.load(img_path).get_fdata()
        pred_data = nib.load(pred_path).get_fdata()

        has_gt = os.path.exists(mask_path)
        if has_gt:
            gt_data = nib.load(mask_path).get_fdata()

        # 确定切片位置 (Z轴中间层)
        z_slice = img_data.shape[2] // 2

        img_slice = img_data[:, :, z_slice]
        pred_slice = pred_data[:, :, z_slice]
        if has_gt:
            gt_slice = gt_data[:, :, z_slice]

        # 旋转调整方向
        img_slice = np.rot90(img_slice, k=1)
        pred_slice = np.rot90(pred_slice, k=1)
        if has_gt:
            gt_slice = np.rot90(gt_slice, k=1)

        # 绘图
        fig, axes = plt.subplots(1, 3 if has_gt else 2, figsize=(12, 4))

        axes[0].imshow(img_slice, cmap='gray')
        axes[0].set_title(f"Image (Axial Slice {z_slice})")
        axes[0].axis('off')

        if has_gt:
            axes[1].imshow(gt_slice, cmap='jet', interpolation='nearest')
            axes[1].set_title("Ground Truth")
            axes[1].axis('off')

            axes[2].imshow(pred_slice, cmap='jet', interpolation='nearest')
            axes[2].set_title("Prediction")
            axes[2].axis('off')
        else:
            axes[1].imshow(pred_slice, cmap='jet', interpolation='nearest')
            axes[1].set_title("Prediction")
            axes[1].axis('off')

        plt.suptitle(original_name)
        plt.tight_layout()

        # 保存图片
        save_path = os.path.join(output_dir, original_name.replace(".nii", ".png"))
        plt.savefig(save_path)
        plt.close()
        print(f"Saved Result Image: {save_path}")


def plot_training_metrics(log_file_path):
    """
    解析日志文件并绘制 Loss 和 Dice 的双坐标轴曲线图
    """
    if not os.path.exists(log_file_path):
        print(f"Error: Log file not found at {log_file_path}")
        return

    epochs, losses, mean_dices = [], [], []

    with open(log_file_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        if "train_loss" in line and "val_dice" in line:
            epoch_match = re.search(r'Epoch (\d+):', line)
            loss_match = re.search(r'train_loss=([0-9.]+)', line)
            dice_match = re.search(r'val_dice=(\[.*?\])', line)

            if epoch_match and loss_match and dice_match:
                epochs.append(int(epoch_match.group(1)))
                losses.append(float(loss_match.group(1)))

                try:
                    dice_values = eval(dice_match.group(1))
                    mean_dices.append(np.mean(dice_values))
                except:
                    pass

    if not epochs:
        print("Warning: No valid training data found in the log file.")
        return

    # 绘图
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Train Loss', color=color)
    ax1.plot(epochs, losses, color=color, label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Validation Mean Dice', color=color)
    ax2.plot(epochs, mean_dices, color=color, label='Val Mean Dice')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Training Progress: Loss vs Dice')
    fig.tight_layout()

    save_path = os.path.join(os.path.dirname(log_file_path), 'training_plot.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Training Plot: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualization utilities for the project.")

    # 使用 --task 参数决定运行哪个画图功能
    parser.add_argument("--task", type=str, default="both", choices=["results", "loss", "both"],
                        help="Choose what to plot: 'results' (inference images), 'loss' (training curves), or 'both'.")

    # 路径参数
    parser.add_argument("--data_dir", type=str, default="./data_interpolated", help="Original data folder")
    parser.add_argument("--pred_dir", type=str, default="./checkpoint/predictions_test",
                        help="Folder containing prediction NIfTI files")
    parser.add_argument("--output_dir", type=str, default="./checkpoint/visualization_test_images",
                        help="Where to save the result images")
    parser.add_argument("--log_path", type=str, default="./checkpoint/monai_unet/loss_log.txt",
                        help="Path to the training log file")

    args = parser.parse_args()

    # 根据 task 参数执行对应功能
    if args.task in ["results", "both"]:
        print("--- Plotting Inference Results ---")
        plot_inference_results(args.data_dir, args.pred_dir, args.output_dir)
        print("\n")

    if args.task in ["loss", "both"]:
        print("--- Plotting Training Metrics ---")
        plot_training_metrics(args.log_path)