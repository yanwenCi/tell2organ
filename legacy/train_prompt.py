import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.custom_dataloaders import mydataloader, PromptDatasetWrapper, get_train_transforms
from src.model_prompt import PromptGuidedUNet

# MONAI 提供的 Dice + BCE / CE 联合损失
from monai.losses import DiceCELoss


# ==========================================
# 器官 ID 和名字
# ==========================================
# 教学点：
# 这里必须和 mask 里的 class index 完全一致。
# 0 是 background，不作为 prompt 训练目标。
ORGAN_LIST = [
    (1, "Bladder"),
    (2, "Bone"),
    (3, "Obturator Internus"),
    (4, "Peripheral Zone"),
    (5, "Transition Zone"),
    (6, "Rectum"),
    (7, "Seminal Vesicle"),
    (8, "Neurovascular Bundle"),
]


def count_trainable_parameters(model):
    """
    统计模型中真正会被训练的参数数量。

    教学点：
    requires_grad=True 的参数才会参与反向传播和 optimizer 更新。
    requires_grad=False 的参数即使在 model 里，也不会被训练。
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_all_parameters(model):
    """
    统计模型总参数数量。
    """
    return sum(p.numel() for p in model.parameters())


def binary_dice_from_logits(logits, labels, threshold=0.5, eps=1e-6):
    """
    根据模型输出 logits 计算 binary Dice。

    Args:
        logits:
            模型原始输出，shape = (Batch, 1, D, H, W)
            注意：这是 logit，还没有经过 sigmoid。

        labels:
            二值标签，shape = (Batch, 1, D, H, W)
            取值应该是 0 或 1。

        threshold:
            sigmoid 后概率大于 threshold 的 voxel 判定为 foreground。

        eps:
            防止除 0 的极小数。

    Returns:
        当前 batch 的平均 Dice，Python float。
    """

    # Step 1:
    # logit -> probability
    probs = torch.sigmoid(logits)

    # Step 2:
    # probability -> binary prediction
    preds = (probs > threshold).float()

    # Step 3:
    # labels 也确保是 float，方便乘法和求和
    labels = labels.float()

    # Step 4:
    # 对每个样本单独计算 Dice
    # 求和维度是 C, D, H, W，也就是除了 batch 维之外全部求和
    intersection = torch.sum(preds * labels, dim=(1, 2, 3, 4))
    pred_sum = torch.sum(preds, dim=(1, 2, 3, 4))
    label_sum = torch.sum(labels, dim=(1, 2, 3, 4))

    dice = (2.0 * intersection + eps) / (pred_sum + label_sum + eps)

    # 返回 batch 平均 Dice
    return dice.mean().item()


def validate_all_organs(model, val_loader, criterion, device):
    """
    对验证集进行更稳定的 prompt validation。

    为什么不用 PromptDatasetWrapper 随机出来的 prompt 直接算 val loss？
    ------------------------------------------------------------
    因为随机 prompt 会导致每个 epoch 验证的目标器官不同，
    val loss 可能出现明显波动，不利于判断模型是否真的变好。

    这里的做法：
    ------------------------------------------------------------
    对每个 validation image，依次输入 8 个 organ prompt：
        prompt = Bladder
        prompt = Bone
        ...
        prompt = Neurovascular Bundle

    每次都从 original_multiclass label 里生成对应的 binary mask。
    这样每个 epoch 的 validation 范围固定，结果更稳定。
    """

    model.eval()

    total_val_loss = 0.0
    total_val_items = 0

    # 每个器官单独累计 Dice，方便观察哪些器官学得好，哪些器官学得差
    organ_dice_sum = {organ_id: 0.0 for organ_id, _ in ORGAN_LIST}
    organ_dice_count = {organ_id: 0 for organ_id, _ in ORGAN_LIST}

    with torch.no_grad():
        for batch_data in val_loader:
            # image shape: (Batch, 1, D, H, W)
            imgs = batch_data["image"].float().to(device)

            # original_multiclass shape: (Batch, 1, D, H, W)
            # 里面的值是 0-8 的类别 ID
            multiclass_labels = batch_data["original_multiclass"].long().to(device)

            batch_size = imgs.shape[0]

            # 对同一批图像，循环测试 8 个 prompt
            for organ_id, organ_name in ORGAN_LIST:
                # Step 1:
                # 构造当前 organ 的 prompt_id
                #
                # 例如 organ_id=1，表示这个 batch 全部要求分割 Bladder。
                prompt_ids = torch.full(
                    size=(batch_size,),
                    fill_value=organ_id,
                    dtype=torch.long,
                    device=device
                )

                # Step 2:
                # 从 multi-class mask 动态生成当前 organ 的 binary mask
                #
                # 例如 organ_id=6:
                # 原 label 中等于 6 的 voxel 变成 1，其他全部变成 0。
                binary_labels = (multiclass_labels == organ_id).float()

                # Step 3:
                # 前向传播
                outputs = model(imgs, prompt_ids)

                # Step 4:
                # 计算 loss
                loss = criterion(outputs, binary_labels)

                total_val_loss += loss.item()
                total_val_items += 1

                # Step 5:
                # 计算当前 organ 的 Dice
                dice = binary_dice_from_logits(outputs, binary_labels)

                organ_dice_sum[organ_id] += dice
                organ_dice_count[organ_id] += 1

    # 计算平均 val loss
    avg_val_loss = total_val_loss / max(total_val_items, 1)

    # 计算每个器官的平均 Dice
    organ_dice = {}
    for organ_id, organ_name in ORGAN_LIST:
        organ_dice[organ_id] = organ_dice_sum[organ_id] / max(organ_dice_count[organ_id], 1)

    # 前景器官 mean Dice
    mean_dice = sum(organ_dice.values()) / len(organ_dice)

    return avg_val_loss, organ_dice, mean_dice


def train():
    # ==========================================
    # 1. 基础设置
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")

    # ==========================================
    # 2. 超参数设置
    # ==========================================
    num_epochs = 50
    batch_size = 2

    # 教学点：
    # 老师建议 U-Net 微调，用小一点的学习率。
    #
    # 10e-6 在 Python 里等于 1e-5。
    # 这里作为 backbone 的学习率。
    backbone_lr = 1e-5

    # prompt encoder、FiLM、binary head 是新加模块。
    # 它们从随机初始化开始训练，所以学习率可以比 backbone 大一点。
    head_lr = 1e-4

    # checkpoint 路径
    pretrained_path = "./checkpoint/monai_unet/best_model.pth"

    # 单独保存 fine-tuning 版本，避免覆盖你之前 frozen prompt model 的结果
    save_dir = "./checkpoint/prompt_model_finetune"
    os.makedirs(save_dir, exist_ok=True)

    log_path = os.path.join(save_dir, "training_log.txt")

    print("========== Prompt Fine-tuning Configuration ==========")
    print(f"num_epochs       = {num_epochs}")
    print(f"batch_size       = {batch_size}")
    print(f"backbone_lr      = {backbone_lr}")
    print(f"head_lr          = {head_lr}")
    print(f"pretrained_path  = {pretrained_path}")
    print(f"save_dir         = {save_dir}")
    print("=====================================================")

    # ==========================================
    # 3. 准备数据集
    # ==========================================
    print("\n📦 正在加载数据集...")

    # 训练集：
    # 使用 baseline 的 mydataloader，再外面包一层 PromptDatasetWrapper。
    #
    # 教学点：
    # PromptDatasetWrapper 不改变 train/valid/test 划分，
    # 只是把 multiclass label 动态转成某个 organ 的 binary label。
    base_train_ds = mydataloader(
        data_path="./data_interpolated",
        phase="train",
        transform=get_train_transforms()
    )
    prompt_train_ds = PromptDatasetWrapper(base_train_ds)

    train_loader = DataLoader(
        prompt_train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    # 验证集：
    # 不使用随机增强。
    #
    # 注意：
    # 虽然这里也包了 PromptDatasetWrapper，
    # 但 validation 时我们主要使用它返回的 original_multiclass，
    # 然后手动对 8 个 organ prompt 全部评估。
    base_val_ds = mydataloader(
        data_path="./data_interpolated",
        phase="valid",
        transform=None
    )
    prompt_val_ds = PromptDatasetWrapper(base_val_ds)

    val_loader = DataLoader(
        prompt_val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    # ==========================================
    # 4. 初始化模型
    # ==========================================
    print("\n🧠 正在初始化 PromptGuidedUNet...")

    # 教学点：
    # freeze_backbone=False 是本轮实验的核心。
    # 这表示 U-Net backbone 会参与训练，但我们会给它很小的学习率。
    model = PromptGuidedUNet(
        pretrained_unet_path=pretrained_path,
        freeze_backbone=False
    ).to(device)

    print("\n========== Parameter Statistics ==========")
    print(f"Total parameters     = {count_all_parameters(model):,}")
    print(f"Trainable parameters = {count_trainable_parameters(model):,}")
    print("==========================================")

    # ==========================================
    # 5. 损失函数
    # ==========================================
    # 教学点：
    # DiceCELoss(sigmoid=True) 适合 binary segmentation。
    #
    # sigmoid=True:
    #   模型输出是 raw logits，loss 内部会自动做 sigmoid。
    #
    # squared_pred=True:
    #   MONAI 中常用的 Dice loss 变体，训练可能更稳定。
    #
    # batch=True:
    #   在 batch 维度上一起计算 Dice，适合小 batch size 情况。
    criterion = DiceCELoss(
        sigmoid=True,
        squared_pred=True,
        batch=True
    )

    # ==========================================
    # 6. Optimizer：分组学习率
    # ==========================================
    # 教学点：
    # 这里不用一个统一学习率。
    #
    # backbone:
    #   已经从 baseline 学过 organ segmentation，不能用太大学习率破坏已有特征。
    #   所以用 1e-5。
    #
    # text_encoder / FiLM / binary_head:
    #   是新模块，需要学得更快一些，所以用 1e-4。
    optimizer = optim.Adam(
        [
            {
                "params": model.backbone.parameters(),
                "lr": backbone_lr
            },
            {
                "params": model.text_encoder.parameters(),
                "lr": head_lr
            },
            {
                "params": model.film_layer.parameters(),
                "lr": head_lr
            },
            {
                "params": model.binary_head.parameters(),
                "lr": head_lr
            },
        ]
    )

    # ==========================================
    # 7. Training Loop
    # ==========================================
    best_val_mean_dice = -1.0

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("epoch,train_loss,val_loss,val_mean_dice,per_organ_dice\n")

        for epoch in range(num_epochs):
            print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

            # ==========================================
            # 7.1 训练阶段
            # ==========================================
            model.train()
            train_loss = 0.0

            for batch_data in train_loader:
                # image: (Batch, 1, D, H, W)
                imgs = batch_data["image"].float().to(device)

                # label: 当前随机 prompt 对应的 binary mask
                # shape: (Batch, 1, D, H, W)
                labels = batch_data["label"].float().to(device)

                # prompt_id: 当前 batch 每个样本对应的目标器官 ID
                # shape: (Batch,)
                prompt_ids = batch_data["prompt_id"].long().view(-1).to(device)

                # 清空上一轮梯度
                optimizer.zero_grad()

                # 前向传播：
                # 输入 image + prompt_id
                # 输出当前 prompt 对应器官的 binary mask logit
                outputs = model(imgs, prompt_ids)

                # 计算 Dice + BCE loss
                loss = criterion(outputs, labels)

                # 反向传播
                loss.backward()

                # 更新参数：
                # backbone 用 1e-5
                # prompt head 用 1e-4
                optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / max(len(train_loader), 1)
            print(f"📈 训练集 Loss: {avg_train_loss:.4f}")

            # ==========================================
            # 7.2 验证阶段
            # ==========================================
            avg_val_loss, organ_dice, val_mean_dice = validate_all_organs(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device
            )

            print(f"📉 验证集 Loss: {avg_val_loss:.4f}")
            print(f"🎯 验证集 Mean Dice: {val_mean_dice:.4f}")

            print("-------- Per-organ Dice --------")
            for organ_id, organ_name in ORGAN_LIST:
                print(f"{organ_name:<24s}: {organ_dice[organ_id]:.4f}")
            print("--------------------------------")

            # 写入日志，方便后面画曲线和写 report
            log_file.write(
                f"{epoch + 1},"
                f"{avg_train_loss:.6f},"
                f"{avg_val_loss:.6f},"
                f"{val_mean_dice:.6f},"
                f"{organ_dice}\n"
            )
            log_file.flush()

            # ==========================================
            # 7.3 保存最佳模型
            # ==========================================
            # 教学点：
            # 对 segmentation 来说，保存标准建议用 validation Dice，
            # 而不是单纯看 loss。
            #
            # Dice 越高，说明预测 mask 和 GT mask 重合越好。
            if val_mean_dice > best_val_mean_dice:
                best_val_mean_dice = val_mean_dice

                save_path = os.path.join(save_dir, "best_prompt_model_finetune.pth")
                torch.save(model.state_dict(), save_path)

                print(
                    f"🌟 发现更好的模型！"
                    f"Val Mean Dice = {best_val_mean_dice:.4f}，"
                    f"已保存至: {save_path}"
                )

            # 每个 epoch 也保存 last model，方便训练中断后排查
            last_path = os.path.join(save_dir, "last_prompt_model_finetune.pth")
            torch.save(model.state_dict(), last_path)

    print("\n🎉 Prompt fine-tuning 训练完成！")
    print(f"最佳 Validation Mean Dice: {best_val_mean_dice:.4f}")
    print(f"训练日志保存至: {log_path}")


if __name__ == "__main__":
    train()