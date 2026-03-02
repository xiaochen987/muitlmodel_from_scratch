from transformers import PreTrainedModel, PretrainedConfig, AutoTokenizer, AutoModelForCausalLM
from PIL import Image
import requests
from transformers import AutoProcessor, AutoModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
import zipfile
from PIL import Image
import io
import os
import json
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from typing import List, Dict, Any
import pandas as pd


class VLMConfig(PretrainedConfig):
    model_type = "vlm_model"
    def __init__(self,llm_model_path = '/root/autodl-tmp/Qwen2.5-7B-Instruct',
                 vision_model_path = '/root/autodl-tmp/siglip2-giant-opt-patch16-384',
                 freeze_vision_model = True,
                 image_pad_num = 64,
                **kwargs):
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
        self.vision_model = AutoModel.from_pretrained(self.config.vision_model_path)
        self.processor = AutoProcessor.from_pretrained(self.config.vision_model_path)
        self.llm_model = AutoModelForCausalLM.from_pretrained(self.config.llm_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_path)
        self.linear1 = nn.Linear(self.vision_model.config.vision_config.hidden_size*9, self.llm_model.config.hidden_size)
        self.linear2 = nn.Linear(self.llm_model.config.hidden_size, self.llm_model.config.hidden_size)
        if self.config.freeze_vision_model:
            for param in self.vision_model.parameters():
                param.requires_grad = False
        for param in self.llm_model.parameters():
            param.requires_grad = False
        
    def forward(self, input_ids, labels, pixel_values, attention_mask=None, image_offsets=None, image_pad_starts=None):
        text_embeds = self.llm_model.get_input_embeddings()(input_ids)
        # 视觉模型将图像分割为固定的patch，每个patch被整体转换为一个向量
        image_embeds = self.vision_model.vision_model(pixel_values).last_hidden_state
        image_embeds = image_embeds[:, 1:, :]
        b, s, d = image_embeds.shape
        # 将9个patch的特征向量连接成一个更宽的向量
        image_embeds = image_embeds.view(b, -1, d*9)  # (b, 196, d) --> (b, 49, d*4) 压缩图片tokens

        image_features = self.linear2(F.silu(self.linear1(image_embeds)))
        # 将 text_embeds 的数据类型转换为与 image_features 相同的类型
        text_embeds = text_embeds.to(image_features.dtype)

        if image_offsets is not None and image_pad_starts is not None:
            inputs_embeds = self.merge_with_flattened_images(text_embeds, image_features, image_offsets, image_pad_starts)
        else:
            inputs_embeds = self.merge_input_ids_with_image_features(image_features, text_embeds, input_ids)

        # inputs_embeds = self.merge_input_ids_with_image_features(image_features, text_embeds, input_ids)
        outputs = self.llm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = outputs[0]
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                logits.view(-1, logits.size(-1)), labels.view(-1).to(logits.device)
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
        
    def merge_input_ids_with_image_features(self, image_features, inputs_embeds, input_ids):
        # 获取图像特征形状(num_images, num_image_patches, embed_dim)
        num_images, num_image_patches, embed_dim = image_features.shape
        # 找到输入序列中所有的图像占位符位置
        batch_indices, image_indices = torch.where(input_ids == self.tokenizer('<|image_pad|>')['input_ids'][0])
        # 将文本嵌入中图像标记位置的向量替换为图像特征
        inputs_embeds[batch_indices, image_indices] = image_features.view(-1, embed_dim)
        
        return inputs_embeds

    def merge_with_flattened_images(self, inputs_embeds, image_features_flat, image_offsets, image_pad_starts):
        # inputs_embeds: (B, L, H)
        # image_features_flat: (num_images, 49, H)
        B, L, H = inputs_embeds.shape
        pad_len = self.config.image_pad_num

        for i in range(B):
            s = int(image_offsets[i].item())
            e = int(image_offsets[i+1].item())
            num_images = e - s
            if num_images <= 0:
                continue

            starts = image_pad_starts[i]
            m = min(len(starts), num_images)
            for j in range(m):
                pos = starts[j]
                inputs_embeds[i, pos:pos+pad_len, :] = image_features_flat[s + j]

        return inputs_embeds

    def prepare_inputs_for_generation(
            self,
            input_ids,
            pixel_values=None,
            attention_mask=None,
            image_offsets=None,
            image_pad_starts=None,
            **kwargs
    ):
        """
        准备生成输入。
        对于自定义的多模态模型，直接返回原始输入，
        让 forward 方法处理具体的嵌入合并逻辑。
        """
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_offsets": image_offsets,
            "image_pad_starts": image_pad_starts,
        }

        # 过滤掉 None 值
        model_inputs = {k: v for k, v in model_inputs.items() if
                        v is not None}

        return model_inputs


class MyDataset(Dataset):
    def __init__(self, images_path, data_path, tokenizer, processor, config):
        super().__init__()
        self.data_path = data_path
        self.images_path = images_path
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        print("loading dataset...")
        self.df = pd.read_parquet(self.data_path)
        print(f"loaded {len(self.df)} samples.")
        
            
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        sample = self.df.iloc[index]
        try:
            image_name = sample['image']
            conversations = json.loads(sample['conversations'])
            q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":conversations[0]['content']}], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', '<|image_pad|>'*self.config.image_pad_num)
            a_text = conversations[1]['content'] + self.tokenizer.eos_token
            q_input_ids = self.tokenizer(q_text)['input_ids']
            a_input_ids = self.tokenizer(a_text)['input_ids']
            input_ids = q_input_ids + a_input_ids
            labels = [-100] * len(q_input_ids) + a_input_ids

            # 将输入序列和标签序列进行错位处理
            # 问题文本: "What is this?" → [q_ids] = [101, 2023, 2003, 2020, 102]
            # 答案文本: "This is a cat."</a_text> → [a_ids] = [2020, 2003, 1037, 10314, 1012, 2] (2为eos_token)
            # 合并前序列：input_ids: [101, 2023, 2003, 2020, 102, 2020, 2003, 1037, 10314, 1012, 2]
            # 合并前序列：labels:    [  0,    0,    0,    0,   0, 2020, 2003, 1037, 10314, 1012, 2] (0为pad_token_id)
            # 偏移处理后：input_ids = input_ids[:-1] = [101, 2023, 2003, 2020, 102, 2020, 2003, 1037, 10314, 1012]
            # 偏移处理后：labels = labels[1:] =        [  0,    0,    0,    0,2020, 2003, 1037,10314,  1012,    2]
            input_ids = input_ids[:-1]
            labels = labels[1:]

            image_pad_id = self.tokenizer('<|image_pad|>')['input_ids'][0]
            pos = [i for i, t in enumerate(input_ids) if t == image_pad_id]
            if len(pos) == 0:
                image_pad_starts = []
                num_images = 0
            else:
                image_pad_starts = [pos[0]]
                num_images = 1

            image_bytes = sample['image_bytes']
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            pixel_values = torch.tensor(self.processor(text=None, images=image)['pixel_values'])
        except Exception as e:
            print("dataset error:", index, repr(e))
            default_image = Image.new('RGB', (384, 384), color='white')
            pixel_values = torch.tensor(self.processor(text=None, images=default_image)['pixel_values'])
            q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":"图片内容是什么\n<image>"}], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', '<|image_pad|>'*self.config.image_pad_num)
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
            'pixel_values': pixel_values,
            'num_images': num_images,
            'image_pad_starts': image_pad_starts
        } 
     

# 这个类解决了深度学习训练中常见的变长序列问题
# 确保同一批次中的所有样本具有相同的序列长度，从而能够高效地进行批量训练。
class MyDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 找出当前批次中所有样本的 input_ids 的最大长度
        max_len = max(len(feature['input_ids']) for feature in features)
        input_ids = []
        labels = []
        pixel_values = []
        attention_mask = []
        offsets = [0]
        pad_starts_batch = []

        for feature in features:
            input_ids.append(feature['input_ids'] + [self.tokenizer.pad_token_id] * (max_len - len(feature['input_ids'])))
            labels.append(feature['labels'] + [-100] * (max_len - len(feature['labels'])))
            # attention_mask是为了忽略padding_token
            attention_mask.append([1] * len(feature['input_ids']) + [0] * (max_len - len(feature['input_ids'])))

            pixel_values.append(feature['pixel_values'])

            num_images = int(feature.get('num_images', 1))
            offsets.append(int(offsets[-1]) + num_images)
            pad_starts_batch.append(feature.get("image_pad_starts", []))
            
            
        return {'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'labels': torch.tensor(labels, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
                'pixel_values': torch.cat(pixel_values, dim=0),
                'image_offsets': torch.tensor(offsets, dtype=torch.long),
                'image_pad_starts': pad_starts_batch}
            
        
        
if __name__ == '__main__':
    config = VLMConfig(vision_model_path='/root/autodl-tmp/autodl-tmp/siglip2-giant-opt-patch16-384', image_pad_num=64)
    model = VLM(config).cuda()
    print(model)
    print(f'模型可训练参数量为：{sum(p.numel() for p in model.parameters() if p.requires_grad)}')
    images_path = 'minimind-v_dataset/pretrain_data.parquet'
    data_path = 'minimind-v_dataset/pretrain_data.parquet'
    tokenizer = AutoTokenizer.from_pretrained(config.llm_model_path)
    processor = AutoProcessor.from_pretrained(config.vision_model_path)
    output_dir = 'save/pretrain' 
    args = TrainingArguments(
        output_dir=output_dir,
        do_train=True,
        per_device_train_batch_size=64,
        learning_rate=1e-4,
        num_train_epochs=3,
        save_steps=500,
        save_total_limit=1,
        fp16=True,
        gradient_accumulation_steps=8,
        logging_steps=100,
        report_to='tensorboard',
        dataloader_pin_memory=True,
        dataloader_num_workers=1
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=MyDataset(images_path, data_path, tokenizer, processor, config),
        data_collator=MyDataCollator(tokenizer)  
    )
    
    trainer.train(resume_from_checkpoint=False)
    trainer.save_model('/root/autodl-tmp/save/pretrain')
    trainer.save_state()
    
    

    
    
