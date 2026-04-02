import pandas as pd
import numpy as np

# =============================
# 1. 读取主数据集（你已处理好的）
# =============================
dataset_path = "datasets/INS/data_9.pkl"
df = pd.read_pickle(dataset_path)

print("主数据集大小:", df.shape)
print("主数据集列名:", df.columns.tolist())

# =============================
# 2. 读取 influencers.txt
# =============================
influencer_path = "datasets/raw_dataset/INSTAGRAM/influencers.txt"

# txt 是 tab 分隔
influencer_df = pd.read_csv(
    influencer_path,
    sep="\t"
)

print("\nInfluencer 数据列名:", influencer_df.columns.tolist())
print(influencer_df.head())

# =============================
# 3. 重命名列，方便 merge
# =============================
influencer_df = influencer_df.rename(columns={
    "Username": "user_name",
    "#Followers": "followers",
    "#Followees": "followees",
    "#Posts": "posts"
})

# 只保留需要的列
influencer_df = influencer_df[["user_name", "followers"]]

# 转为数值（防止字符串）
influencer_df["followers"] = pd.to_numeric(
    influencer_df["followers"],
    errors="coerce"
)

print("\nInfluencer 样本数:", len(influencer_df))

# =============================
# 4. merge（左连接，保留所有 UGC）
# =============================
df = df.merge(
    influencer_df,
    on="user_name",
    how="left"
)

print("\n合并后 followers 缺失比例:",
      df["followers"].isna().mean())

# =============================
# 5. followers 均值填充
# =============================
followers_mean = influencer_df["followers"].mean()
print("Followers 均值:", followers_mean)

df["followers"] = df["followers"].fillna(followers_mean)

# =============================
# 6. sanity check（不做 log）
# =============================
print("\nfollowers 描述统计:")
print(df["followers"].describe())

# =============================
# 7. 保存新数据集
# =============================
save_path = "datasets/INS/dataset_with_followers.pkl"
df.to_pickle(save_path)

print("\n✅ 处理完成，保存至:", save_path)
