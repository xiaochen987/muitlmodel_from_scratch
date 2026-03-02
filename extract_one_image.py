import pandas as pd
import os

# 读取预训练数据
df = pd.read_parquet('minimind-v_dataset\\pretrain_data.parquet')

print(f"数据集大小: {len(df)}")
print(f"列名: {df.columns.tolist()}")
print(df['conversations'].iloc[0])

