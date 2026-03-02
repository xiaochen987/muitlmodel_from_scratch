import pandas as pd

# 读取 parquet 文件
df = pd.read_parquet('data\\train-00000-of-00001.parquet')

# 查看列名（确保有 prompt 和 response）
print(df.columns)

# 看看这一列是不是空的
print(df.iloc[2])

# 查看总行数
print(len(df))

