import pandas as pd
from pathlib import Path


#处理源数据成pkl


def process_meta_data(csv_path, pkl_path):

# 1. 读取CSV文件
    df = pd.read_csv(csv_path)

    #元数据
    target_columns = ['image_id','user_id','user_subscribers','video_duration','title_length','tag_num','desc_length']  # 要提取的列名
    extracted_data = df[target_columns].copy()  # 复制避免警告
    
    #text
    cols_to_combine = ['category', 'title', 'tags', 'description']
    missing_combine_cols = [col for col in cols_to_combine if col not in df.columns]
    if missing_combine_cols:
        raise ValueError(f"CSV文件中缺少需要拼接的列：{missing_combine_cols}")
    print(f"确认需要拼接的列：{cols_to_combine}（均存在）")

   
    for col in cols_to_combine:    # 将NaN替换为空字符串
        df[col] = df[col].fillna('')  # 缺失值替换为空白
    
    extracted_data["text"]  = df[cols_to_combine].agg(';'.join, axis=1)   # 拼接

    #求label
    cols_to_sum = ["Day 1", "Day 2","Day 3","Day 4","Day 5","Day 6","Day 7","Day 8","Day 9","Day 10","Day 11","Day 12","Day 13","Day 14","Day 15","Day 16","Day 17","Day 18","Day 19","Day 20","Day 21", "Day 22","Day 23","Day 24","Day 25","Day 26","Day 27","Day 28","Day 29","Day 30"]
    missing_cols = [col for col in cols_to_sum if col not in df.columns]
    if missing_cols:
        print(f"CSV文件中缺少列：{missing_cols}")

    non_numeric_cols = [col for col in cols_to_sum if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric_cols:
       print(f"以下列不是数值型，无法求和：{non_numeric_cols}")
    
    extracted_data["label"] = df[cols_to_sum].sum(axis=1)
    print(f"label列计算完成，添加后数据总列数: {extracted_data.shape[1]} (包含label)")
    print(f"最终保存的所有列名: {extracted_data.columns.tolist()}")
    extracted_data.to_pickle(pkl_path)

    print(f"一共保存 {len(extracted_data)} 条记录")



if __name__ == "__main__":
    dataset_path = Path("")
    
    csv_path = r"/sda/home/temp/xxxx/SKAPP-main/datasets/raw_dataset/SMTPD/basic_view_pn.csv"
    path = r"datasets/SMTPD/dataset.pkl"

    dataset = process_meta_data(csv_path, path)#创建dataset.pkl【里面有'image_id','user_id','category','title','tags','description','user_subscribers','video_duration','title_length','tag_num','desc_length'】
    print('Process meta data done!')







