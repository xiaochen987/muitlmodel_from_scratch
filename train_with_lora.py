"""
使用LoRA训练VLM模型的完整示例
展示如何在不使用PEFT库的情况下应用LoRA微调
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoProcessor, PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch.nn.functional as F
import pandas as pd
import json
from PIL import Image
import io
from typing import List, Dict, Any
from lora_manual_implementation import (
    LoRALinear, LoRAConfig, apply_lora_to_model,
    save_lora_weights, merge_and_save_model, print_trainable_parameters
)


# ============================================================================
# VLM模型定义（简化版，基于你的代码）
# ============================================================================

class VLMConfig(PretrainedConfig):
    model_type = "vlm_model"

    def __init__(
        self,
        llm_model_path='Qwen/Qwen2.5-7B-Instruct',
        vision_model_path='google/siglip-so400m-patch14-384',
        freeze_vision_model=True,
        image_pad_num=64,
        **kwargs
    ):
        self.vision_model_path = vision_model_path
        self.llm_model_path = llm_model_path
        self.freeze_vision_model = freeze_vision_model
        self.image_pad_num = image_pad_num
        super().__init__(**kwargs)


class VLM(PreTrainedModel):
    config_class = VLMConfig

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        # 加载视觉模型
        self.vision_model = AutoModel.from_pretrained(self.config.vision_model_path)
        self.processor = AutoProcessor.from_pretrained(self.config.vision_model_path)

        # 加载语言模型
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            self.config.llm_model_path,
            torch_dtype=torch.float16
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_path)

        # 连接层（这些层可以应用LoRA）
        self.linear1 = nn.Linear(
            self.vision_model.config.vision_config.hidden_size * 9,
            self.llm_model.config.hidden_size
        )
        self.linear2 = nn.Linear(
            self.llm_model.config.hidden_size,
            self.llm_model.config.hidden_size
        )

        # 冻结基础模型
        if self.config.freeze_vision_model:
            for param in self.vision_model.parameters():
                param.requires_grad = False

        for param in self.llm_model.parameters():
            param.requires_grad = False

    def forward(self, input_ids, labels, pixel_values, attention_mask=None):
        # 文本嵌入
        text_embeds = self.llm_model.get_input_embeddings()(input_ids)

        # 图像特征提取
        image_embeds = self.vision_model.vision_model(pixel_values).last_hidden_state
        image_embeds = image_embeds[:, 1:, :]
        b, s, d = image_embeds.shape

        # 重组图像特征
        image_embeds = image_embeds.view(b, -1, d * 9)

        # 投影到语言模型空间
        image_features = self.linear2(F.silu(self.linear1(image_embeds)))
        text_embeds = text_embeds.to(image_features.dtype)

        # 合并文本和图像特征
        inputs_embeds = self.merge_input_ids_with_image_features(
            image_features, text_embeds, input_ids
        )

        # 语言模型前向传播
        outputs = self.llm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = outputs[0]

        # 计算损失
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                logits.view(-1, logits.size(-1)),
                labels.view(-1).to(logits.device)
            )

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def merge_input_ids_with_image_features(self, image_features, inputs_embeds, input_ids):
        """合并图像特征和文本嵌入"""
        num_images, num_image_patches, embed_dim = image_features.shape
        batch_indices, image_indices = torch.where(
            input_ids == self.tokenizer('<|image_pad|>')['input_ids'][0]
        )
        inputs_embeds[batch_indices, image_indices] = image_features.view(-1, embed_dim)
        return inputs_embeds


# ============================================================================
# 简化的数据集类
# ============================================================================

class SimpleVLM_dataset(Dataset):
    """简化的VLM数据集"""

    def __init__(self, data_path, tokenizer, processor, config, max_samples=100):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.max_samples = max_samples

        print("加载数据集...")
        self.df = pd.read_parquet(data_path)
        if len(self.df) > max_samples:
            self.df = self.df.iloc[:max_samples]
        print(f"加载了 {len(self.df)} 个样本")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        sample = self.df.iloc[index]
        try:
            # 解析对话
            conversations = json.loads(sample['conversations'])

            # 构建输入文本
            q_text = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "You are a helpful assistant."},
                 {"role": "user", "content": conversations[0]['content']}],
                tokenize=False,
                add_generation_prompt=True
            ).replace('<image>', '<|image_pad|>' * self.config.image_pad_num)

            a_text = conversations[1]['content'] + self.tokenizer.eos_token

            # Tokenize
            q_input_ids = self.tokenizer(q_text)['input_ids']
            a_input_ids = self.tokenizer(a_text)['input_ids']
            input_ids = q_input_ids + a_input_ids
            labels = [-100] * len(q_input_ids) + a_input_ids

            # 序列偏移
            input_ids = input_ids[:-1]
            labels = labels[1:]

            # 处理图像
            image_bytes = sample['image_bytes']
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            pixel_values = torch.tensor(
                self.processor(text=None, images=image)['pixel_values']
            )

        except Exception as e:
            print(f"数据加载错误 (index={index}): {e}")
            # 返回默认样本
            pixel_values = torch.zeros(3, 384, 384)
            q_text = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "You are a helpful assistant."},
                 {"role": "user", "content": "图片内容是什么\n<image>"}],
                tokenize=False,
                add_generation_prompt=True
            ).replace('<image>', '<|image_pad|>' * self.config.image_pad_num)
            a_text = '图片内容为空' + self.tokenizer.eos_token

            q_input_ids = self.tokenizer(q_text)['input_ids']
            a_input_ids = self.tokenizer(a_text)['input_ids']
            input_ids = q_input_ids + a_input_ids
            labels = [-100] * len(q_input_ids) + a_input_ids
            input_ids = input_ids[:-1]
            labels = labels[1:]

        return {
            'input_ids': input_ids,
            'labels': labels,
            'pixel_values': pixel_values
        }


class DataCollator:
    """数据整理器"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(f['input_ids']) for f in features)

        input_ids = []
        labels = []
        attention_mask = []
        pixel_values = []

        for f in features:
            input_ids.append(f['input_ids'] + [self.tokenizer.pad_token_id] * (max_len - len(f['input_ids'])))
            labels.append(f['labels'] + [-100] * (max_len - len(f['labels'])))
            attention_mask.append([1] * len(f['input_ids']) + [0] * (max_len - len(f['input_ids'])))
            pixel_values.append(f['pixel_values'])

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'pixel_values': torch.stack(pixel_values, dim=0)
        }


# ============================================================================
# 训练函数
# ============================================================================

def train_with_lora(
    data_path: str,
    output_dir: str,
    lora_rank: int = 8,
    lora_alpha: float = 16,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 1e-4,
    num_epochs: int = 3,
    max_samples: int = 100
):
    """
    使用LoRA训练VLM模型

    Args:
        data_path: 训练数据路径
        output_dir: 输出目录
        lora_rank: LoRA秩
        lora_alpha: LoRA缩放因子
        batch_size: 批次大小
        gradient_accumulation_steps: 梯度累积步数
        learning_rate: 学习率
        num_epochs: 训练轮数
        max_samples: 最大样本数（用于快速测试）
    """

    print("=" * 80)
    print("LoRA训练VLM模型")
    print("=" * 80)

    # 1. 创建模型和配置
    print("\n[1/7] 创建模型...")
    config = VLMConfig(
        vision_model_path='google/siglip-so400m-patch14-384',
        image_pad_num=64
    )
    model = VLM(config).cuda()

    # 统计原始模型参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型创建完成，总参数: {total_params:,}")

    # 2. 应用LoRA
    print("\n[2/7] 应用LoRA...")
    lora_config = LoRAConfig(
        rank=lora_rank,
        alpha=lora_alpha,
        dropout=0.1,
        target_modules=["linear1", "linear2"]  # 对连接层应用LoRA
    )
    model = apply_lora_to_model(model, lora_config)

    # 3. 打印可训练参数
    print("\n[3/7] 参数统计...")
    print_trainable_parameters(model)

    # 4. 准备数据
    print("\n[4/7] 准备数据集...")
    tokenizer = model.tokenizer
    processor = model.processor
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = SimpleVLM_dataset(
        data_path=data_path,
        tokenizer=tokenizer,
        processor=processor,
        config=config,
        max_samples=max_samples
    )

    data_collator = DataCollator(tokenizer)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=0
    )
    print(f"✓ 数据加载完成，共 {len(train_dataset)} 个样本")

    # 5. 设置优化器
    print("\n[5/7] 设置优化器...")
    # 只优化LoRA参数
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate
    )
    print(f"✓ 优化器创建完成")

    # 6. 训练循环
    print("\n[6/7] 开始训练...")
    model.train()

    global_step = 0
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 80)

        epoch_loss = 0
        for step, batch in enumerate(train_dataloader):
            # 移动到GPU
            batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            # 前向传播
            outputs = model(**batch)
            loss = outputs.loss / gradient_accumulation_steps

            # 反向传播
            loss.backward()

            epoch_loss += outputs.loss.item()

            # 梯度累积
            if (step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                # 打印日志
                if global_step % 10 == 0:
                    avg_loss = epoch_loss / (step + 1)
                    print(f"  Step {global_step}: Loss={avg_loss:.4f}")

        avg_epoch_loss = epoch_loss / len(train_dataloader)
        print(f"\n  Epoch {epoch + 1} 平均损失: {avg_epoch_loss:.4f}")

    # 7. 保存权重
    print("\n[7/7] 保存权重...")
    import os
    os.makedirs(output_dir, exist_ok=True)

    # 保存LoRA权重
    lora_path = f"{output_dir}/lora_weights.pt"
    save_lora_weights(model, lora_path)

    # 保存完整模型（包含LoRA）
    model_path = f"{output_dir}/model_with_lora.pt"
    torch.save(model.state_dict(), model_path)
    print(f"✓ 完整模型已保存到: {model_path}")

    # 可选：合并权重
    print("\n合并LoRA权重到原始模型...")
    merged_path = f"{output_dir}/merged_model.pt"
    merge_and_save_model(model, merged_path)

    print("\n" + "=" * 80)
    print("训练完成!")
    print("=" * 80)


# ============================================================================
# 主函数
# ============================================================================

if __name__ == "__main__":
    # 配置参数
    DATA_PATH = "minimind-v_dataset/pretrain_data.parquet"
    OUTPUT_DIR = "./checkpoints/lora_vlm"

    # 训练模型
    train_with_lora(
        data_path=DATA_PATH,
        output_dir=OUTPUT_DIR,
        lora_rank=8,
        lora_alpha=16,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        num_epochs=2,
        max_samples=50  # 使用50个样本快速测试
    )
