import pandas as pd
import pickle
import os
import numpy as np

# ====================== 1. 核心配置（仅需确认路径） ======================
pseudo_label_path = "./datasets/ICIP/merged_pseudo_labels.pkl"
target_pkl_path = "./datasets/ICIP/dataset_v1.pkl"
output_path = "./datasets/ICIP/dataset_with_pseudo_label_final.pkl"

# ====================== 2. 通用工具函数（新增伪标签去重） ======================
def read_pkl_to_df(file_path, required_cols=None):
    """读取pkl文件并转为标准化DataFrame，统一image_id格式，保留原始索引"""
    try:
        data = pd.read_pickle(file_path)
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)
    except Exception as e:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        data = pd.DataFrame(data)
    
    # 保留原始索引（用于恢复/验证顺序）
    data = data.reset_index(drop=False, names='_original_index')
    
    if required_cols:
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"文件 {file_path} 缺失必要列：{missing_cols}")
    
    # 统一image_id格式，避免匹配失败
    data['image_id'] = data['image_id'].astype(str).str.strip()
    
    return data

def dedup_pseudo_labels(df):
    """
    仅处理伪标签的重复ID：保留每个image_id第一次出现的行，删除后续重复行
    伪标签内部顺序不变，目标数据不受影响
    """
    print("\n=== 处理伪标签重复ID（仅删除伪标签的重复，保留第一次出现） ===")
    # 统计去重前的信息
    before_dedup_len = len(df)
    before_dup_ids = df['image_id'].value_counts()[df['image_id'].value_counts() > 1].index.tolist()
    
    # 核心：按image_id去重，保留第一次出现的行（keep='first'），顺序不变
    df_dedup = df.drop_duplicates(subset=['image_id'], keep='first').reset_index(drop=True)
    
    # 统计去重后信息
    after_dedup_len = len(df_dedup)
    removed_dup_num = before_dedup_len - after_dedup_len
    
    print(f"伪标签去重前行数：{before_dedup_len}")
    print(f"伪标签去重后行数：{after_dedup_len}")
    print(f"删除伪标签重复行数：{removed_dup_num}")
    if before_dup_ids:
        print(f"伪标签中删除的重复ID（示例）：{before_dup_ids[:5]}...")
    print(f"✅ 伪标签去重完成，保留每个ID第一次出现的伪标签值")
    
    return df_dedup

def detect_duplicate_ids(df):
    """仅检测重复ID（用于提示，不做删除）"""
    id_counts = df['image_id'].value_counts()
    duplicate_ids = id_counts[id_counts > 1].index.tolist()
    
    print(f"\n=== 重复ID检测结果（仅提示，不处理） ===")
    print(f"数据总行数：{len(df)}")
    print(f"唯一image_id数量：{len(id_counts)}")
    print(f"包含重复的image_id数量：{len(duplicate_ids)}")
    if duplicate_ids:
        print(f"⚠️  检测到重复image_id（已按原始顺序保留）：{duplicate_ids[:5]}...")  # 仅展示前5个
    else:
        print(f"✅ 未检测到重复的image_id")
    
    return duplicate_ids

# ====================== 3. 主流程（伪标签去重后再合并） ======================
if __name__ == "__main__":
    # ---------------------- 3.1 读取数据（保留原始索引） ----------------------
    print("=== 1. 读取数据 ===")
    # 读取伪标签数据（验证必要列）
    pseudo_df = read_pkl_to_df(pseudo_label_path, required_cols=['image_id', 'pseudo_label', 'confidence'])
    print(f"伪标签数据（去重前）：{len(pseudo_df)} 行，列名：{pseudo_df.columns.tolist()[:5]}...")
    
    # 核心新增：先对伪标签去重（仅删伪标签的重复ID）
    pseudo_df = dedup_pseudo_labels(pseudo_df)
    print(f"伪标签数据（去重后）：{len(pseudo_df)} 行")
    
    # 读取目标数据（验证必要列，保存原始顺序）
    target_df = read_pkl_to_df(target_pkl_path, required_cols=['image_id'])
    original_image_ids = target_df['image_id'].tolist()  # 保存原始image_id顺序
    print(f"\n原始目标数据：{len(target_df)} 行，列名：{target_df.columns.tolist()[:5]}...")
    
    # 可选：检测目标数据重复ID（仅提示）
    detect_duplicate_ids(target_df)
    
    # ---------------------- 3.2 合并伪标签（按原始顺序，不去重） ----------------------
    print("\n=== 2. 合并伪标签（保留所有行+原始顺序） ===")
    # 修改点：同时选择伪标签和置信度列
    merged_df = pd.merge(
        target_df,
        pseudo_df[['image_id', 'pseudo_label', 'confidence']],  # 新增 confidence
        on='image_id',
        how='left',  # 保留目标数据所有行，伪标签匹配不上则为NaN
        sort=False   # 核心：不排序，严格保留目标数据原始顺序
    )
    
    # 统计合并结果
    matched_num = merged_df['pseudo_label'].notna().sum()
    unmatched_num = merged_df['pseudo_label'].isna().sum()
    print(f"合并后总行数：{len(merged_df)}（和目标数据行数一致）")
    print(f"成功匹配伪标签行数：{matched_num}")
    print(f"未匹配伪标签行数：{unmatched_num}")
    
    # 额外统计置信度匹配情况
    conf_matched = merged_df['confidence'].notna().sum()
    print(f"成功匹配置信度行数：{conf_matched}（应与伪标签匹配数一致）")
    
    # ---------------------- 3.3 验证最终结果（重点：顺序是否一致） ----------------------
    print("\n=== 3. 验证最终结果 ===")
    print(f"目标数据行数：{len(target_df)}")
    print(f"合并后数据行数：{len(merged_df)}")
    
    # 验证image_id顺序和原始完全一致
    final_image_ids = merged_df['image_id'].tolist()
    if original_image_ids == final_image_ids:
        print("✅ 最终数据的image_id顺序和原始目标数据完全一致！")
    else:
        # 定位第一个不一致的位置（仅提示）
        for i, (o, f) in enumerate(zip(original_image_ids, final_image_ids)):
            if o != f:
                print(f"❌ 第{i}个ID不一致：原始={o}，最终={f}")
                break
    
    # 展示前5行核心字段（增加置信度列）
    print(f"\n最终数据前5行（仅展示核心字段）：")
    show_cols = ['_original_index', 'image_id', 'pseudo_label', 'confidence'] + [
        col for col in merged_df.columns if col not in ['_original_index', 'image_id', 'pseudo_label', 'confidence', 'label']
    ][:3]
    print(merged_df[show_cols].head())
    
    # ---------------------- 3.4 清理临时列并保存结果 ----------------------
    print("\n=== 4. 保存数据 ===")
    # 删除临时索引列，恢复原始数据结构
    final_df = merged_df.drop(columns=['_original_index'], errors='ignore')
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # 保存（保留所有行+原始顺序）
    final_df.to_pickle(output_path)
    print(f"最终数据已保存至：{output_path}")
    print(f"✅ 合并完成！所有行按原始顺序保留，伪标签和置信度已匹配（伪标签重复ID已删除）。")