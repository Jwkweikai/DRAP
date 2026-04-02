import pandas as pd
import numpy as np
import os

def preview_mean_pooling_vec(file_path, num_rows=100, max_chars=500):
    print(f"\n{'='*100}")
    print(f"📂 文件: {file_path}")
    print('-'*100)

    if not os.path.exists(file_path):
        print("❌ 文件不存在！")
        return

    try:
        df = pd.read_pickle(file_path)
    except Exception as e:
        print(f"❌ 读取出错: {e}")
        return

    if 'mean_pooling_vec' not in df.columns:
        print("⚠️ 该文件中没有列：'mean_pooling_vec'")
        return

    print(f"✅ 列存在，共 {len(df)} 行\n")
    print(f"🪄 前 {num_rows} 行 'mean_pooling_vec' 数据（仅显示前 {max_chars} 个字符）:\n")

    for i in range(min(num_rows, len(df))):
        vec = df.iloc[i]['mean_pooling_vec']
        val_str = str(vec)  # 直接将其转为字符串
        
        # 限制显示最大字符数
        if len(val_str) > max_chars:
            val_str = val_str[:max_chars] + "..."
        
        print(f"第 {i+1:03d} 行: {val_str}")
    print('-'*100)


if __name__ == "__main__":
    file_path = "datasets/ICIP/train.pkl"
    preview_mean_pooling_vec(file_path)
