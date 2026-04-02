import pandas as pd

# ====================== 你只需要改这里 ======================
target_pkl    = "./datasets/ICIP/dataset_v1.pkl"          # 你的目标数据
pseudo_pkl    = "./datasets/ICIP/merged_pseudo_labels.pkl"  # 你的伪标签
# ==========================================================

# 读取
df_target = pd.read_pickle(target_pkl)
df_pseudo = pd.read_pickle(pseudo_pkl)

# 统一格式
df_target["image_id"] = df_target["image_id"].astype(str).str.strip()
df_pseudo["image_id"] = df_pseudo["image_id"].astype(str).str.strip()

# 取出所有 ID
ids_target = set(df_target["image_id"])
ids_pseudo = set(df_pseudo["image_id"])

print("="*60)
print("🔍 检查 image_id 是否完全对齐（只检查，不修改）")
print("="*60)

print(f"目标数据 ID 数量：{len(ids_target)}")
print(f"伪标签数据 ID 数量：{len(ids_pseudo)}")
print()

# 检查缺失：目标里有，但伪标签里没有
missing_in_pseudo = ids_target - ids_pseudo
# 检查多余：伪标签里有，但目标里没有
extra_in_pseudo = ids_pseudo - ids_target

if len(missing_in_pseudo) == 0 and len(extra_in_pseudo) == 0:
    print("✅ 完美：两个文件的 image_id 完全对齐！可以放心合并！")
else:
    print("❌ 有问题：image_id 没有完全对齐！")
    print()

if len(missing_in_pseudo) > 0:
    print(f"⚠️  目标里有，但伪标签里**没有**的 ID（共 {len(missing_in_pseudo)} 个）：")
    print(sorted(list(missing_in_pseudo))[:10], "...")

if len(extra_in_pseudo) > 0:
    print(f"⚠️  伪标签里有，但目标里**没有**的 ID（共 {len(extra_in_pseudo)} 个）：")
    print(sorted(list(extra_in_pseudo))[:10], "...")

print("\n你现在的结论：")
print("- 只要上面显示 ✅ 完全对齐 → 直接合并，绝对没问题")
print("- 如果显示 ❌ 有问题 → 我可以帮你一键对齐，不删行、不改顺序")