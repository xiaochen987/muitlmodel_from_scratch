import pandas as pd
import io
from PIL import Image
import os

def view_images_from_parquet(parquet_file, output_dir='extracted_images', max_images=10):
    """
    从 parquet 文件中提取图片并保存

    Args:
        parquet_file: parquet 文件路径
        output_dir: 输出目录
        max_images: 最大提取图片数量
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 读取 parquet 文件
    print(f"正在读取 {parquet_file}...")
    df = pd.read_parquet(parquet_file)

    print(f"数据集列名: {df.columns.tolist()}")
    print(f"数据集大小: {len(df)}")
    print(f"\n前几行数据预览:")
    print(df.head(3))

    # 查找包含图片数据的列
    image_columns = []
    for col in df.columns:
        # 检查列名
        if 'image' in col.lower() or 'img' in col.lower():
            image_columns.append(col)

    if not image_columns:
        # 如果列名中没有图片，检查数据类型
        for col in df.columns:
            sample = df[col].iloc[0] if len(df) > 0 else None
            if sample is not None:
                # 检查是否是 bytes 类型
                if isinstance(sample, bytes):
                    image_columns.append(col)
                    print(f"找到二进制数据列: {col}")

    print(f"\n找到的图片列: {image_columns}")

    # 提取图片
    for idx, col in enumerate(image_columns[:3]):  # 最多处理3列
        print(f"\n处理列: {col}")
        col_output_dir = os.path.join(output_dir, col)
        os.makedirs(col_output_dir, exist_ok=True)

        count = 0
        for i in range(min(len(df), max_images)):
            try:
                img_data = df[col].iloc[i]

                if img_data is None:
                    continue

                # 如果是 bytes 类型
                if isinstance(img_data, bytes):
                    img = Image.open(io.BytesIO(img_data))

                    # 保存图片
                    output_path = os.path.join(col_output_dir, f"image_{i}.png")
                    img.save(output_path)
                    print(f"保存: {output_path}, 尺寸: {img.size}")
                    count += 1

                # 如果是字典类型（某些数据集格式）
                elif isinstance(img_data, dict) and 'bytes' in img_data:
                    img = Image.open(io.BytesIO(img_data['bytes']))
                    output_path = os.path.join(col_output_dir, f"image_{i}.png")
                    img.save(output_path)
                    print(f"保存: {output_path}, 尺寸: {img.size}")
                    count += 1

            except Exception as e:
                print(f"处理第 {i} 行时出错: {e}")
                continue

        print(f"从列 '{col}' 提取了 {count} 张图片到 {col_output_dir}")

if __name__ == "__main__":
    # 处理预训练数据
    print("=" * 60)
    print("处理预训练数据")
    print("=" * 60)
    view_images_from_parquet(
        'minimind-v_dataset/pretrain_data.parquet',
        output_dir='extracted_pretrain_images',
        max_images=5
    )

    # 处理 SFT 数据
    print("\n" + "=" * 60)
    print("处理 SFT 数据")
    print("=" * 60)
    view_images_from_parquet(
        'minimind-v_dataset/sft_data.parquet',
        output_dir='extracted_sft_images',
        max_images=5
    )
