import torch
import torch.nn as nn
from monai.networks.nets import UNet


# ==========================================
# Step 5: 简单文本 / Prompt 编码器
# ==========================================
class SimpleTextEncoder(nn.Module):
    def __init__(self, num_classes=9, embed_dim=256, out_channels=16):
        """
        num_classes:
            一共有 9 个类别 ID：
            0 是 Background，1-8 是具体器官。

        embed_dim:
            每个 prompt ID 会先被映射成一个 256 维的向量。
            你可以把它理解成“每个器官都有一个可学习的密码”。

        out_channels:
            最终输出的 prompt 特征维度。
            这里必须设置成 16，因为后面要和 U-Net backbone 输出的 16 通道特征图做 FiLM 融合。
        """
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=num_classes,
            embedding_dim=embed_dim
        )

        # MLP 用来把 256 维 prompt embedding 压缩到 16 维。
        # 这样它就能和图像特征的 channel 数对齐。
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, out_channels)
        )

    def forward(self, prompt_id):
        """
        prompt_id shape:
            正常情况下是 (Batch,)

        例子:
            prompt_id = [1, 6, 4]
            表示 batch 中三个样本分别要求分割 Bladder、Rectum、Peripheral Zone。
        """

        # 防御性处理：
        # 有时候 DataLoader 可能会把 prompt_id 变成 (Batch, 1)，这里统一压成 (Batch,)
        prompt_id = prompt_id.view(-1).long()

        # 查表得到 prompt embedding: (Batch,) -> (Batch, 256)
        x = self.embedding(prompt_id)

        # MLP 投影到 16 维: (Batch, 256) -> (Batch, 16)
        out = self.mlp(x)

        return out


# ==========================================
# Step 6: FiLM 融合层
# ==========================================
class FiLMLayer(nn.Module):
    def __init__(self, text_dim=16, feature_dim=16):
        """
        text_dim:
            prompt encoder 输出的维度，这里是 16。

        feature_dim:
            图像特征的 channel 数，这里也是 16。

        FiLM 的目标：
            根据 prompt 生成 gamma 和 beta，
            然后用它们去调制图像特征。
        """
        super().__init__()

        # 教学点 1:
        # FiLM 需要两个调制参数：
        # gamma: 控制放大 / 缩小哪些通道
        # beta: 控制平移 / 偏置哪些通道
        self.projection = nn.Linear(text_dim, feature_dim * 2)

    def forward(self, image_features, text_features):
        """
        image_features shape:
            (Batch, 16, Depth, Height, Width)

        text_features shape:
            (Batch, 16)

        输出:
            被 prompt 调制后的图像特征，shape 仍然是：
            (Batch, 16, Depth, Height, Width)
        """

        # 1. 用 prompt 特征生成 FiLM 参数
        # (Batch, 16) -> (Batch, 32)
        params = self.projection(text_features)

        # 2. 把 32 维切成两个 16 维
        gamma, beta = torch.chunk(params, chunks=2, dim=1)

        # 3. 维度对齐

        gamma = gamma.view(gamma.size(0), gamma.size(1), 1, 1, 1)
        beta = beta.view(beta.size(0), beta.size(1), 1, 1, 1)

        # 4. FiLM 核心公式
        # F' = (1 + gamma) * F + beta
        modulated_features = (1 + gamma) * image_features + beta

        return modulated_features


# ==========================================
# Step 7.3: Prompt-Guided U-Net
# ==========================================
class PromptGuidedUNet(nn.Module):
    def __init__(self, pretrained_unet_path=None, freeze_backbone=False):
        super().__init__()

        # 1. 构建 U-Net backbone
        self.backbone = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=16,
            channels=(16, 32, 64, 128, 256),
            num_res_units=2,
            strides=(2, 2, 2, 2),
        )


        # 2. 加载 baseline U-Net 预训练权重
        if pretrained_unet_path is not None:
            print(f"🔄 正在加载预训练 baseline U-Net: {pretrained_unet_path}")

            pretrained_dict = torch.load(pretrained_unet_path, map_location="cpu")
            model_dict = self.backbone.state_dict()

            filtered_dict = {
                k: v for k, v in pretrained_dict.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }

            # 用 baseline 中可复用的参数更新当前 backbone
            model_dict.update(filtered_dict)
            self.backbone.load_state_dict(model_dict)

            print(
                f"✅ 预训练权重加载完成：复用了 {len(filtered_dict)} / {len(pretrained_dict)} 层。"
            )
            print(
                "⚠️  shape 不匹配的层通常是最后输出层；这些层会保持随机初始化，"
                "所以后续让 U-Net 低学习率微调是合理的。"
            )

        else:
            print("⚠️ 没有提供 pretrained_unet_path，U-Net backbone 将从随机初始化开始。")

        # 3. 冻结或微调 backbone
        self.set_backbone_trainable(trainable=not freeze_backbone)


        # 4. Prompt encoder
        # 输入 prompt_id，输出 16 维 prompt 特征
        self.text_encoder = SimpleTextEncoder(
            num_classes=9,
            embed_dim=256,
            out_channels=16
        )

        # 5. FiLM 层
        # 用 prompt 特征去调制图像特征
        self.film_layer = FiLMLayer(
            text_dim=16,
            feature_dim=16
        )

        # 6. Binary segmentation head
        # 1x1x1 Conv 的作用：
        # 把 16 通道的调制后特征压缩成 1 通道。
        #
        # 输出 shape:
        #     (Batch, 1, D, H, W)
        #
        # 这个 1 通道表示：
        #     当前 prompt 对应器官的 foreground logit。
        self.binary_head = nn.Conv3d(
            in_channels=16,
            out_channels=1,
            kernel_size=1
        )

    def set_backbone_trainable(self, trainable=True):
        """
        控制 U-Net backbone 是否参与训练。

        trainable=True:
            backbone 参数 requires_grad=True，会被 optimizer 更新。

        trainable=False:
            backbone 参数 requires_grad=False，只作为固定特征提取器。
        """

        for param in self.backbone.parameters():
            param.requires_grad = trainable

        if trainable:
            print("🟢 U-Net backbone 状态：可训练，将使用小学习率进行 fine-tuning。")
        else:
            print("🔒 U-Net backbone 状态：已冻结，只训练 prompt head。")

    def forward(self, img, prompt_id):
        """
        img shape:
            (Batch, 1, D, H, W)

        prompt_id shape:
            (Batch,)

        output shape:
            (Batch, 1, D, H, W)
        """

        # Step A:
        # 用 U-Net backbone 提取图像特征
        # 输出不是 9 类 mask，而是 16 通道 feature map
        image_features = self.backbone(img)

        # Step B:
        # 把 prompt_id 编码成 16 维向量
        text_features = self.text_encoder(prompt_id)

        # Step C:
        # 用 FiLM 根据 prompt 调制图像特征
        modulated_features = self.film_layer(image_features, text_features)

        # Step D:
        # 输出当前 prompt 对应器官的 binary mask logit
        out = self.binary_head(modulated_features)

        return out


# ==========================================
# 简单结构测试
if __name__ == "__main__":
    print("🚀 启动 PromptGuidedUNet 结构测试...\n")

    # 测试时可以不加载预训练权重，只检查 forward 是否能跑通
    model = PromptGuidedUNet(
        pretrained_unet_path=None,
        freeze_backbone=False
    )

    batch_size = 2

    # 假图像:
    # (Batch, Channel, Depth, Height, Width)
    dummy_img = torch.randn(batch_size, 1, 48, 64, 64)

    # 假 prompt:
    # 第一个样本要求分割 Bladder，第二个样本要求分割 Rectum
    dummy_prompt = torch.tensor([1, 6], dtype=torch.long)

    print(f"📦 输入图像维度: {dummy_img.shape}")
    print(f"🗣️ 输入 prompt 维度: {dummy_prompt.shape}")

    output = model(dummy_img, dummy_prompt)

    print(f"🎯 输出 mask logit 维度: {output.shape}")

    assert output.shape == (batch_size, 1, 48, 64, 64), "❌ 输出维度不对！"

    print("✅ 模型结构测试通过。")