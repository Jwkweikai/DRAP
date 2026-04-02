import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# -------------------------------
# 安全保存函数
# -------------------------------
def safe_to_pickle(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_pickle(path)

# -------------------------------
# 1️⃣ 分割数据集训练、验证、测试 8:1:1
# -------------------------------
def split_and_save_pkl(input_path, train_path, valid_path, test_path):
    dataset = pd.read_pickle(input_path)
    train_data, valid_data = train_test_split(dataset, test_size=0.2, random_state=42)
    valid_data, test_data = train_test_split(valid_data, test_size=0.5, random_state=42)

    for df in [train_data, valid_data, test_data]:
        df.reset_index(drop=True, inplace=True)

    safe_to_pickle(train_data, train_path)
    safe_to_pickle(valid_data, valid_path)
    safe_to_pickle(test_data, test_path)

# -------------------------------
# 2️⃣ 创建检索池：训练+验证
# -------------------------------
def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):
    train_data = pd.read_pickle(train_path)
    valid_data = pd.read_pickle(valid_path)

    retrieval_pool = pd.concat([train_data, valid_data], axis=0)
    retrieval_pool.reset_index(drop=True, inplace=True)
    safe_to_pickle(retrieval_pool, retrieval_pool_path)
    return retrieval_pool

# -------------------------------
# 3️⃣ 相似度计算
# -------------------------------
def calculate_similarity(all_retrieval_result, N):
    n_values = all_retrieval_result.sum(axis=0)
    similarity = np.dot(all_retrieval_result, np.log((N - n_values + 0.5) / (n_values + 0.5)))
    return similarity

# -------------------------------
# 4️⃣ 检索主函数（CPU 版本 + 批处理）
# -------------------------------
def retrieval_data(retrieval_num, data_path, retrieval_pool_path, batch_size=128):
    dataset = pd.read_pickle(retrieval_pool_path)
    data = pd.read_pickle(data_path)

    # 转换 user_id 为数字编码
    dataset["user_id"] = dataset["user_id"].astype("category").cat.codes
    data["user_id"] = data["user_id"].astype("category").cat.codes

    all_features = ["user_subscribers", "user_id", "video_duration"]
    dataset_array = dataset[all_features].to_numpy()
    data_array = data[all_features].to_numpy()
    N = len(dataset)

    retrieved_item_id_list = []
    retrieved_item_similarity_list = []
    retrieved_label_list = []
    retrieved_contacts_list = []

    for start_idx in tqdm(range(0, len(data), batch_size)):
        end_idx = min(start_idx + batch_size, len(data))
        batch_queries = data_array[start_idx:end_idx]

        for i in range(batch_queries.shape[0]):
            query_features = batch_queries[i]

            similarities = calculate_similarity((dataset_array == query_features).astype(int), N)
            similarities[start_idx + i] = 0  # 避免自身匹配

            retrieval_indices = np.argsort(similarities)[::-1][:retrieval_num]
            retrieved_items = dataset.iloc[retrieval_indices]

            retrieved_item_id_list.append(retrieved_items['image_id'].tolist())
            retrieved_item_similarity_list.append(similarities[retrieval_indices].tolist())
            retrieved_label_list.append(retrieved_items['label'].tolist())
            retrieved_contacts_list.append(retrieved_items['user_subscribers'].tolist())

    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_item_similarity_list
    data['retrieved_label'] = retrieved_label_list
    data['retrieved_contacts_list'] = retrieved_contacts_list

    safe_to_pickle(data, data_path)

# -------------------------------
# 5️⃣ 拼接检索特征
# -------------------------------
def stack_retrieved_feature(train_path, valid_path, test_path):
    df_train = pd.read_pickle(train_path)
    df_valid = pd.read_pickle(valid_path)
    df_test = pd.read_pickle(test_path)

    df_database = pd.concat([df_train, df_valid, df_test], axis=0)
    df_database.reset_index(drop=True, inplace=True)

    # image_id -> index 映射，O(1) 查找
    id2index = {img_id: idx for idx, img_id in enumerate(df_database['image_id'])}

    def process(df, path):
        retrieved_visual_feature_embedding_cls_list = []
        retrieved_visual_feature_embedding_mean_list = []
        retrieved_textual_feature_embedding_list = []
        retrieve_label_list = []
        retrieved_contacts_list = []

        for i in tqdm(range(len(df)), desc=f"Stack {os.path.basename(path)}"):
            id_list = df['retrieved_item_id'][i]

            cls_list, mean_list, text_list, label_list, contacts_list = [], [], [], [], []

            for item_id in id_list:
                idx = id2index[item_id]
                cls_list.append(df_database['cls_vec'][idx])
                mean_list.append(df_database['mean_pooling_vec'][idx])
                text_list.append(df_database['merged_text_vec'][idx])
                label_list.append(df_database['label'][idx])
                contacts_list.append(df_database['user_subscribers'][idx])

            retrieved_visual_feature_embedding_cls_list.append(cls_list)
            retrieved_visual_feature_embedding_mean_list.append(mean_list)
            retrieved_textual_feature_embedding_list.append(text_list)
            retrieve_label_list.append(label_list)
            retrieved_contacts_list.append(contacts_list)

        df['retrieved_visual_feature_embedding_cls'] = retrieved_visual_feature_embedding_cls_list
        df['retrieved_visual_feature_embedding_mean'] = retrieved_visual_feature_embedding_mean_list
        df['retrieved_textual_feature_embedding'] = retrieved_textual_feature_embedding_list
        df['retrieved_label_list'] = retrieve_label_list
        df['retrieved_contacts_list'] = retrieved_contacts_list

        safe_to_pickle(df, path)

    process(df_train, train_path)
    process(df_valid, valid_path)
    process(df_test, test_path)

# -------------------------------
# 6️⃣ 主函数
# -------------------------------
if __name__ == "__main__":
    dataset_path = r'datasets/SMTPD/dataset.pkl'
    train_path = r'datasets/SMTPD/train2.pkl'
    valid_path = r'datasets/SMTPD/valid2.pkl'
    test_path = r'datasets/SMTPD/test2.pkl'
    retrieval_pool_path = r'datasets/SMTPD/retrieval_pool.pkl'

    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)
    print("✅ Split dataset done!")

    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)
    print("✅ Create retrieval pool done!")

    retrieval_data(500, train_path, retrieval_pool_path)
    retrieval_data(500, valid_path, retrieval_pool_path)
    retrieval_data(500, test_path, retrieval_pool_path)
    print("✅ Retrieval done!")

    stack_retrieved_feature(train_path, valid_path, test_path)
    print("✅ Stack retrieved feature done!")
