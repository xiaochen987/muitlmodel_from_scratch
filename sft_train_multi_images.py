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
import pandas as pd
import json
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoConfig
from PIL import Image
from train import VLMConfig, VLM


def find_assistant_tokens(tokenizer, target):
    result = []
    start_index =0
    end_index = 0
    while start_index <= len(target)-1:
        if target[start_index]!=tokenizer('assistant')['input_ids'][0]:
            start_index+=1
            end_index+=1
        else:
            end_index+=1
            if target[end_index]==tokenizer('<|im_end|>')['input_ids'][0]:
                result.append((start_index+1,end_index+1))
                start_index=end_index+1
    return result

def get_image_pad_starts(input_ids, image_pad_id, image_pad_num):
    # 找出所有 image_pad token 的位置，并按每 image_pad_num 个为一组取起点
    pos = [i for i, t in enumerate(input_ids) if t == image_pad_id]
    if len(pos) == 0:
        return []
    if len(pos) % image_pad_num != 0:
        # 数据里 <image> 数与图片数/替换不一致时会触发
        return []
    return [pos[k] for k in range(0, len(pos), image_pad_num)]



class SftMultiImageDataset(Dataset):
    def __init__(self, images_path, data_path, tokenizer, processor, config):
        super().__init__()
        self.data_path = data_path
        self.images_path = images_path
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        
        self.datas = pd.read_parquet(self.data_path)
        self.image_pad_token = "<|image_pad|>"
        self.image_pad_id = tokenizer.convert_tokens_to_ids(self.image_pad_token)
        
            
    def __len__(self):
        return len(self.datas)
    
    def __getitem__(self, index):
        sample = self.datas.iloc[index]
        try:
            images = sample['images']
            image_paths = [image_info['path'] for image_info in images]
            conversations = list(sample['conversation'])
            messages = [{"role":"system", "content":'You are a helpful assistant.'}]
            messages.extend(conversations)
            # text = tokenizer.apply_chat_template(messages, \
            #     tokenize=False, \
            #     ).replace('<image>', '<|vision_start|>' + '<|image_pad|>'*self.config.image_pad_num + '<|vision_end|>')
            text = tokenizer.apply_chat_template(messages, \
                tokenize=False, \
                ).replace('<image>', '<|image_pad|>'*self.config.image_pad_num + '\n')
            input_ids = tokenizer(text)['input_ids']
            indexs = find_assistant_tokens(tokenizer, input_ids)
            labels = len(input_ids) * [-100]
            for index in indexs:
                labels[index[0]:index[1]] = input_ids[index[0]:index[1]]
            input_ids = input_ids[:-1]
            labels = labels[1:]
        
            images = []
            for image_name in image_paths:
                image = Image.open(os.path.join(self.images_path, image_name)).convert('RGB')
                images.append(image)
            
            pixel_values = self.processor(text=None, images=images)['pixel_values']

            # 计算每张图片对于的span起点
            image_pad_starts = get_image_pad_starts(input_ids, self.image_pad_id, self.config.image_pad_num)
     
       
        except:
            
            default_image = Image.new('RGB', (224, 224), color='white')
            pixel_values = self.processor(text=None, images=default_image)['pixel_values']
            # q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":"图片内容是什么\n<image>"}], \
            #     tokenize=False, \
            #     add_generation_prompt=True).replace('<image>', '<|vision_start|>' + '<|image_pad|>'*self.config.image_pad_num + '<|vision_end|>')
            q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":"图片内容是什么\n<image>"}], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', '<|image_pad|>'*self.config.image_pad_num + '\n')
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
            'num_images': len(image_pad_starts),
            'image_pad_starts': image_pad_starts,
        }   

class MultiImageCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(f['input_ids']) for f in features)
        input_ids, labels, attention_mask =[], [], []
        flat_pixels = []
        offsets = [0]
        pad_starts_batch = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.tokenizer.pad_token_id] * pad_len)
            labels.append(f["labels"] + [-100] * (max_len - len(f["labels"])))
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad_len)

            n_img = int(f['num_images'])
            pad_starts_batch.append(f["image_pad_starts"])

            if n_img > 0:
                flat_pixels.extend(f['pixel_values'])
            # 传统做法常常会把一个batch中所有样本 pad 成统一最大图数
            # Flattened Batching通俗讲把一批样本里所有图片/视频帧/视觉块，先统统摊平成一个大列表一起过视觉模型
            # 再用一张“索引表”（offsets）告诉模型：这些视觉结果分别属于哪条样本、该插回文本的哪个位置。
            # image_offsets = [0, 3, 4, 6]
            # 含义是：
            # 样本1 用 flat 的 [0:3]（3 张）
            # 样本2 用 flat 的 [3:4]（1 张）
            # 样本3 用 flat 的 [4:6]（2 张）
            offsets.append(offsets[-1] + n_img)

        if len(flat_pixels) > 0:
            pixel_values = torch.cat(flat_pixels, dim=0)
        else:
            pixel_values = torch.empty((0, 3, 224, 224))

            
        return {'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'labels': torch.tensor(labels, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),

                'pixel_values': pixel_values,
                'image_offsets': torch.tensor(offsets, dtype=torch.long),
                'image_pad_starts': pad_starts_batch,}


if __name__ == '__main__':
    config = VLMConfig()
    processor = AutoProcessor.from_pretrained("/home/user/Downloads/siglip-base-patch16-224")
    tokenizer = AutoTokenizer.from_pretrained('/home/user/Downloads/Qwen2.5-0.5B-Instruct')
    AutoConfig.register("vlm_model", VLMConfig)
    AutoModelForCausalLM.register(VLMConfig, VLM)
    model = AutoModelForCausalLM.from_pretrained('/home/user/wyf/train_multimodal_from_scratch/save/sft')
    
    for name, param in model.named_parameters():
        if 'linear' in name or 'vision_model':
            param.requires_grad = False
        if 'llm_model' in name:
            param.requires_grad = True
    print(f'模型参数量为：{sum(p.numel() for p in model.parameters())}') 
    print(f'模型可训练参数量为：{sum(p.numel() for p in model.parameters() if p.requires_grad)}') 
    images_path = '/home/user/wyf/train_multimodal_from_scratch/data/sharegpt4v'
    data_path = '/home/user/wyf/train_multimodal_from_scratch/dataset/train-00000-of-00001.parquet'
    output_dir = 'save/sft_multi_image_v2' 
    args = TrainingArguments(
        output_dir=output_dir,
        do_train=True,
        per_device_train_batch_size=4,
        learning_rate=1e-5,
        num_train_epochs=1,
        save_steps=500,
        save_total_limit=2,
        fp16=True,
        gradient_accumulation_steps=2,
        logging_steps=1,
        report_to='tensorboard',
        dataloader_pin_memory=True,
        dataloader_num_workers=1
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=SftMultiImageDataset(images_path, data_path, tokenizer, processor, config),
        data_collator=MultiImageCollator(tokenizer)
    )
    
    trainer.train(resume_from_checkpoint=False)
    trainer.save_model('save/sft_multi_image_v2')
    trainer.save_state()
