import pandas as pd
from collections import Counter
import re

# 读取parquet文件
df = pd.read_parquet('minimind-v_dataset/sft_data.parquet')

print(f"总对话数: {len(df)}")
print(f"\n列名: {df.columns.tolist()}")
print(f"\n前几行数据示例:")
print(df.head())

# 分析conversation中<image>标签个数
image_counts = []

for idx, row in df.iterrows():
    # 检查conversation列
    if 'conversations' in row or 'conversation' in row:
        conv_key = 'conversations' if 'conversations' in row else 'conversation'
        conversation = row[conv_key]

        if conversation is None:
            count = 0
        elif isinstance(conversation, str):
            # 统计<image>标签出现次数
            count = conversation.count('<image>')
        elif isinstance(conversation, list):
            # 如果是列表，遍历每个对话轮次
            count = 0
            for turn in conversation:
                if isinstance(turn, dict):
                    # 检查value字段
                    for key in ['value', 'content', 'text']:
                        if key in turn and turn[key]:
                            count += str(turn[key]).count('<image>')
                elif isinstance(turn, str):
                    count += turn.count('<image>')
        else:
            count = 0
    else:
        count = 0

    image_counts.append(count)

# 统计图片个数分布
count_distribution = Counter(image_counts)

print(f"\n{'='*50}")
print(f"图片个数分类统计:")
print(f"{'='*50}")
print(f"图片个数\t对话数\t占比")
print(f"{'-'*50}")

total = len(image_counts)
for count in sorted(count_distribution.keys()):
    num_conversations = count_distribution[count]
    percentage = (num_conversations / total) * 100
    print(f"{count}\t\t{num_conversations}\t{percentage:.2f}%")

print(f"{'-'*50}")
print(f"总计\t\t{total}\t100.00%")

# 详细统计
print(f"\n{'='*50}")
print(f"详细统计信息:")
print(f"{'='*50}")
print(f"平均图片个数: {sum(image_counts) / len(image_counts):.2f}")
print(f"最少图片个数: {min(image_counts)}")
print(f"最多图片个数: {max(image_counts)}")
print(f"包含图片的对话数: {sum(1 for c in image_counts if c > 0)}")
print(f"不含图片的对话数: {sum(1 for c in image_counts if c == 0)}")

# 显示几个示例
print(f"\n{'='*50}")
print(f"示例对话:")
print(f"{'='*50}")
for count in sorted(count_distribution.keys()):
    examples = [i for i, c in enumerate(image_counts) if c == count][:2]  # 取前2个示例
    if examples:
        print(f"\n包含 {count} 个<image>标签的对话示例:")
        for idx in examples:
            row = df.iloc[idx]
            print(f"  - 索引 {idx}")
            # 显示conversation中的<image>标签
            conv_key = 'conversations' if 'conversations' in row else 'conversation'
            conversation = row[conv_key]
            if isinstance(conversation, str):
                # 截取包含<image>的部分
                if '<image>' in conversation:
                    matches = list(re.finditer(r'.{0,30}<image>.{0,30}', conversation))
                    for match in matches[:3]:  # 最多显示3个
                        print(f"    ...{match.group()}...")
            elif isinstance(conversation, list) and len(conversation) > 0:
                for turn in conversation[:2]:  # 显示前2个轮次
                    if isinstance(turn, dict):
                        for key in ['value', 'content', 'text']:
                            if key in turn and turn[key] and '<image>' in str(turn[key]):
                                text = str(turn[key])
                                # 显示包含<image>的上下文
                                matches = list(re.finditer(r'.{0,30}<image>.{0,30}', text))
                                for match in matches[:2]:
                                    print(f"    [{key}] ...{match.group()}...")
                                break
