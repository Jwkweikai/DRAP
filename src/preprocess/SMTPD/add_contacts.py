import pandas as pd

# 路径
csv_path = r"datasets/raw_dataset/SMTPD/basic_view_pn.csv"
old_pkl_path = r"datasets/SMTPD/dataset.pkl"
new_pkl_path = r"datasets/SMTPD/dataset_with_contacts.pkl"

# 1. 读取原始 pkl
dataset = pd.read_pickle(old_pkl_path)
print("原始 pkl 列名：", dataset.columns.tolist())
print("原始样本数：", len(dataset))

# 2. 读取 csv
df_csv = pd.read_csv(csv_path)

# 3. 必要列检查
required_cols = ["image_id", "description"]
missing = [c for c in required_cols if c not in df_csv.columns]
if missing:
    raise ValueError(f"CSV 中缺少列：{missing}")

# 4. 只保留需要的列
df_desc = df_csv[["image_id", "description"]].copy()
df_desc["description"] = df_desc["description"].fillna("")

# 5. 按 image_id 对齐 merge
dataset_new = dataset.merge(
    df_desc,
    on="image_id",
    how="left"
)

# 6. 改列名
dataset_new = dataset_new.rename(columns={"description": "contacts"})
dataset_new["contacts"] = dataset_new["contacts"].fillna("")

# 7. 保存为新的 pkl
dataset_new.to_pickle(new_pkl_path)

print("✅ 新 pkl 已保存：", new_pkl_path)
print("新 pkl 列名：", dataset_new.columns.tolist())
print("contacts 缺失数量：", (dataset_new["contacts"] == "").sum())
