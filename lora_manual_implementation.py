"""
完整的LoRA (Low-Rank Adaptation) 手动实现
包含：LoRA层、模型注入、训练、保存加载、权重合并
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Any
import json
import os
from dataclasses import dataclass


# ============================================================================
# 1. LoRA层实现
# ============================================================================

class LoRALinear(nn.Module):
    """
    LoRA适配器层，用于替换原始的Linear层

    原理: output = Wx + BAx * scaling
    - W: 冻结的原始权重矩阵
    - B, A: 可训练的低秩矩阵 (rank << min(d_in, d_out))
    - scaling: 缩放因子 alpha / rank
    """

    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16,
        dropout: float = 0.0
    ):
        super().__init__()
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # 冻结原始参数
        for param in self.original_layer.parameters():
            param.requires_grad = False

        in_features = original_layer.in_features
        out_features = original_layer.out_features

        # 初始化LoRA参数
        # A: 使用随机初始化 (Kaiming初始化)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)

        # B: 使用零初始化 (初始时BA=0, 不影响原始模型)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # 可选的dropout层
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else None

        # 标记为LoRA层，便于后续识别
        self.is_lora = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始线性变换
        original_output = self.original_layer(x)

        # LoRA路径: x -> A -> B -> scaling
        lora_output = x @ self.lora_A.T  # (batch, seq_len, rank)
        lora_output = lora_output @ self.lora_B.T  # (batch, seq_len, out_features)
        lora_output = lora_output * self.scaling

        # 应用dropout（如果有的话）
        if self.lora_dropout is not None:
            lora_output = self.lora_dropout(lora_output)

        # 合并原始输出和LoRA输出
        return original_output + lora_output

    def merge_weights(self) -> None:
        """
        将LoRA权重合并到原始权重中
        W_new = W + (alpha / rank) * B @ A
        合并后可以删除LoRA参数，不增加推理开销
        """
        # 获取原始权重
        W = self.original_layer.weight.data  # (out_features, in_features)

        # 计算LoRA增量
        delta_W = (self.lora_B @ self.lora_A) * self.scaling  # (out_features, in_features)

        # 更新原始权重
        self.original_layer.weight.data = W + delta_W

        # 如果有bias，保持不变（LoRA通常不添加bias）

    def unmerge_weights(self) -> None:
        """撤销合并，恢复原始权重（需要保存原始权重）"""
        if hasattr(self, 'original_weight'):
            self.original_layer.weight.data = self.original_weight.clone()


class LoRAEmbedding(nn.Module):
    """
    针对Embedding层的LoRA实现
    常用于微调embedding层（如token embedding）
    """

    def __init__(
        self,
        original_layer: nn.Embedding,
        rank: int = 8,
        alpha: float = 16
    ):
        super().__init__()
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # 冻结原始参数
        for param in self.original_layer.parameters():
            param.requires_grad = False

        num_embeddings = original_layer.num_embeddings
        embedding_dim = original_layer.embedding_dim

        # LoRA矩阵
        self.lora_A = nn.Parameter(torch.randn(rank, embedding_dim) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(num_embeddings, rank))

        self.is_lora = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始embedding查找
        original_output = self.original_layer(x)

        # LoRA路径
        lora_output = F.embedding(x, self.original_layer.weight)  # 获取baseline
        lora_output = lora_output @ self.lora_A.T @ self.lora_B.T * self.scaling

        return original_output + lora_output


# ============================================================================
# 2. LoRA配置和注入逻辑
# ============================================================================

@dataclass
class LoRAConfig:
    """LoRA配置类"""
    rank: int = 8
    alpha: float = 16
    dropout: float = 0.0
    target_modules: List[str] = None  # 目标模块名称模式，如 ["q_proj", "v_proj"]
    bias: str = "none"  # "none", "all", "lora_only"

    def __post_init__(self):
        if self.target_modules is None:
            # 默认针对attention的QKV和O投影
            self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]


def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    """通过名称获取模型中的模块"""
    names = name.split('.')
    module = model
    for n in names:
        module = getattr(module, n)
    return module


def set_module_by_name(model: nn.Module, name: str, new_module: nn.Module) -> None:
    """通过名称设置模型中的模块"""
    names = name.split('.')
    module = model
    for n in names[:-1]:
        module = getattr(module, n)
    setattr(module, names[-1], new_module)


def apply_lora_to_model(
    model: nn.Module,
    config: LoRAConfig,
    exclude_modules: List[str] = None
) -> nn.Module:
    """
    将LoRA应用到模型的所有目标层

    Args:
        model: 原始模型
        config: LoRA配置
        exclude_modules: 要排除的模块名称列表

    Returns:
        应用LoRA后的模型
    """
    if exclude_modules is None:
        exclude_modules = []

    lora_count = 0
    total_params = 0
    lora_params = 0

    # 遍历模型的所有命名模块
    for name, module in model.named_modules():
        # 检查是否应该跳过
        if any(exclude in name for exclude in exclude_modules):
            continue

        # 检查是否是目标模块
        is_target = any(target in name for target in config.target_modules)

        if is_target:
            if isinstance(module, nn.Linear):
                # 创建LoRA替换层
                lora_layer = LoRALinear(
                    module,
                    rank=config.rank,
                    alpha=config.alpha,
                    dropout=config.dropout
                )

                # 替换原始层
                set_module_by_name(model, name, lora_layer)
                lora_count += 1

                # 统计参数量
                original_params = module.in_features * module.out_features
                lora_params_count = (
                    module.in_features * config.rank +
                    module.out_features * config.rank
                )
                total_params += original_params
                lora_params += lora_params_count

                print(f"✓ Applied LoRA to: {name} "
                      f"({module.in_features} -> {module.out_features}, "
                      f"rank={config.rank})")

            elif isinstance(module, nn.Embedding):
                # 对于embedding层
                lora_layer = LoRAEmbedding(
                    module,
                    rank=config.rank,
                    alpha=config.alpha
                )
                set_module_by_name(model, name, lora_layer)
                lora_count += 1
                print(f"✓ Applied LoRA to Embedding: {name}")

    print(f"\nLoRA应用完成:")
    print(f"  - 替换层数: {lora_count}")
    print(f"  - 原始参数量: {total_params:,}")
    print(f"  - LoRA参数量: {lora_params:,}")
    print(f"  - 参数比例: {lora_params / total_params * 100:.2f}%")

    return model


# ============================================================================
# 3. LoRA权重保存和加载
# ============================================================================

def save_lora_weights(model: nn.Module, save_path: str) -> None:
    """
    保存模型的LoRA权重

    Args:
        model: 训练后的模型
        save_path: 保存路径
    """
    lora_state_dict = {}

    for name, param in model.named_parameters():
        if 'lora_' in name:
            # 保存LoRA参数
            lora_state_dict[name] = param.data.cpu()

    # 保存配置信息
    config = {
        'lora_rank': None,
        'lora_alpha': None,
    }

    # 尝试从模型中获取配置
    for name, module in model.named_modules():
        if hasattr(module, 'is_lora') and module.is_lora:
            if hasattr(module, 'rank'):
                config['lora_rank'] = module.rank
            if hasattr(module, 'alpha'):
                config['lora_alpha'] = module.alpha
            break

    checkpoint = {
        'lora_weights': lora_state_dict,
        'config': config
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    print(f"✓ LoRA权重已保存到: {save_path}")


def load_lora_weights(model: nn.Module, load_path: str) -> nn.Module:
    """
    加载LoRA权重到模型

    Args:
        model: 应用过LoRA的模型
        load_path: 权重文件路径

    Returns:
        加载权重后的模型
    """
    checkpoint = torch.load(load_path, map_location='cpu')
    lora_weights = checkpoint['lora_weights']

    # 加载权重
    model_state_dict = model.state_dict()
    for name, param in lora_weights.items():
        if name in model_state_dict:
            model_state_dict[name].copy_(param)
            print(f"  ✓ Loaded: {name}")
        else:
            print(f"  ✗ Skip (not found): {name}")

    print(f"✓ LoRA权重已从 {load_path} 加载")
    return model


# ============================================================================
# 4. LoRA权重合并
# ============================================================================

def merge_and_save_model(
    model: nn.Module,
    save_path: str,
    save_original: bool = False
) -> None:
    """
    合并LoRA权重到原始模型并保存

    Args:
        model: 训练后的模型
        save_path: 保存路径
        save_original: 是否保存合并前的原始权重
    """
    # 遍历所有LoRA层并合并
    for name, module in model.named_modules():
        if hasattr(module, 'is_lora') and module.is_lora:
            if isinstance(module, LoRALinear):
                # 保存原始权重（如果需要）
                if save_original:
                    module.original_weight = module.original_layer.weight.data.clone()

                # 合并权重
                module.merge_weights()
                print(f"  ✓ Merged: {name}")

    # 保存完整模型
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"✓ 合并后的模型已保存到: {save_path}")


# ============================================================================
# 5. 训练辅助函数
# ============================================================================

def print_trainable_parameters(model: nn.Module) -> None:
    """打印模型的可训练参数统计"""
    trainable_params = 0
    all_param = 0

    for name, param in model.named_parameters():
        num_params = param.numel()
        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params

    print(f"\n可训练参数统计:")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  总参数: {all_param:,}")
    print(f"  可训练比例: {100 * trainable_params / all_param:.2f}%")


def freeze_model_except_lora(model: nn.Module) -> None:
    """
    冻结除LoRA外的所有参数
    确保只有LoRA参数参与训练
    """
    for name, param in model.named_parameters():
        if 'lora_' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True


# ============================================================================
# 6. 示例：在简单模型上使用LoRA
# ============================================================================

class SimpleTransformer(nn.Module):
    """一个简单的Transformer模型用于演示"""

    def __init__(self, vocab_size: int, d_model: int = 512, nhead: int = 8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = self.transformer(x)
        x = self.output_proj(x)
        return x


def example_usage():
    """演示如何使用LoRA"""

    print("=" * 60)
    print("LoRA手动实现示例")
    print("=" * 60)

    # 1. 创建原始模型
    print("\n1. 创建模型...")
    model = SimpleTransformer(vocab_size=10000, d_model=512)
    print(f"✓ 模型创建完成，总参数: {sum(p.numel() for p in model.parameters()):,}")

    # 2. 应用LoRA
    print("\n2. 应用LoRA...")
    lora_config = LoRAConfig(
        rank=8,
        alpha=16,
        dropout=0.1,
        target_modules=["output_proj"]  # 只对输出层应用LoRA
    )
    model = apply_lora_to_model(model, lora_config)

    # 3. 打印可训练参数
    print("\n3. 可训练参数统计:")
    print_trainable_parameters(model)

    # 4. 模拟训练步骤
    print("\n4. 模拟训练...")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4
    )

    # 创建虚拟数据
    batch_size = 4
    seq_len = 32
    x = torch.randint(0, 10000, (batch_size, seq_len))
    y = torch.randint(0, 10000, (batch_size, seq_len))

    # 前向传播
    output = model(x)
    loss = F.cross_entropy(output.reshape(-1, 10000), y.reshape(-1))
    print(f"  Loss: {loss.item():.4f}")

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("  ✓ 训练步骤完成")

    # 5. 保存LoRA权重
    print("\n5. 保存LoRA权重...")
    save_lora_weights(model, "checkpoints/lora_weights.pt")

    # 6. 合并权重
    print("\n6. 合并LoRA权重...")
    merge_and_save_model(model, "checkpoints/merged_model.pt")

    print("\n" + "=" * 60)
    print("示例完成!")
    print("=" * 60)


# ============================================================================
# 7. 针对当前项目的VLM模型LoRA应用
# ============================================================================

def apply_lora_to_vlm(vlm_model, target_modules=["linear1", "linear2"], rank=8, alpha=16):
    """
    针对当前项目的VLM模型应用LoRA

    Args:
        vlm_model: VLM模型实例
        target_modules: 要应用LoRA的模块名称
        rank: LoRA秩
        alpha: LoRA缩放因子
    """
    config = LoRAConfig(
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        target_modules=target_modules
    )

    vlm_model = apply_lora_to_model(vlm_model, config)

    return vlm_model


if __name__ == "__main__":
    # 运行示例
    example_usage()
