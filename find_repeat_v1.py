import pandas as pd

def check_dup_id_label(pkl_path, output_csv_path="./dup_id_label_details.csv"):
    """
    检测pkl文件中重复image_id，并展示其对应的label列详情
    :param pkl_path: 待检查的pkl文件路径
    :param output_csv_path: 重复ID的label详情导出路径（可选）
    """
    # 1. 读取pkl文件，统一image_id格式
    print(f"【1/4】正在读取文件：{pkl_path}")
    df = pd.read_pickle(pkl_path)
    df = df.reset_index(drop=True)  # 重置索引，避免混乱
    df['image_id'] = df['image_id'].astype(str).str.strip()  # 统一格式，避免格式假重复
    
    # 2. 检测重复的image_id
    print(f"【2/4】正在检测重复image_id...")
    id_counts = df['image_id'].value_counts()
    dup_ids = id_counts[id_counts > 1].index.tolist()  # 所有重复的image_id
    
    if not dup_ids:
        print(" 未检测到任何重复的image_id！")
        return
    
    # 3. 提取重复ID的所有行，展示label详情
    print(f"【3/4】共检测到 {len(dup_ids)} 个重复的image_id，以下是label详情：")
    print("-" * 80)
    dup_rows_list = []  # 收集所有重复行，用于导出CSV
    
    for idx, dup_id in enumerate(dup_ids, 1):
        # 提取该ID的所有行
        dup_rows = df[df['image_id'] == dup_id].copy()
        # 添加行索引列，方便定位
        dup_rows['原始行索引'] = dup_rows.index
        # 只保留关键列：原始行索引、image_id、label
        dup_rows_simplified = dup_rows[['原始行索引', 'image_id', 'label']]
        
        # 打印该ID的详情
        print(f"\n【重复ID {idx}】：{dup_id}")
        print(f"  出现次数：{len(dup_rows)} 次")
        print(f"  对应的label值：{dup_rows['label'].tolist()}")
        print(f"  详细信息：")
        print(dup_rows_simplified.to_string(index=False))
        
        # 收集到列表，用于导出
        dup_rows_list.append(dup_rows_simplified)
    
    # 4. 导出重复ID的label详情到CSV（方便本地查看）
    print(f"\n【4/4】正在导出重复ID的label详情到：{output_csv_path}")
    df_dup_all = pd.concat(dup_rows_list, ignore_index=True)
    df_dup_all.to_csv(output_csv_path, index=False, encoding='utf-8')
    print(f" 导出完成！可直接用Excel/记事本打开CSV文件查看。")


if __name__ == "__main__":

    target_pkl_path = r'datasets/ICIP/dataset.pkl'
    # 执行检查
    check_dup_id_label(target_pkl_path)