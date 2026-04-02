import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import setproctitle

def split_and_save_pkl(input_path, train_path, valid_path, test_path):
    # split the dataset into train/validation/test sets and save them as pickle files
    dataset = pd.read_pickle(input_path)

    train_data, valid_data = train_test_split(dataset, test_size=0.2, random_state=42)
    valid_data, test_data = train_test_split(valid_data, test_size=0.5, random_state=42)

    train_data.reset_index(drop=True, inplace=True)
    valid_data.reset_index(drop=True, inplace=True)
    test_data.reset_index(drop=True, inplace=True)

    train_data.to_pickle(train_path)
    valid_data.to_pickle(valid_path)
    test_data.to_pickle(test_path)


def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):
    # merge train and validation data to form a retrieval pool
    train_data = pd.read_pickle(train_path)
    valid_data = pd.read_pickle(valid_path)

    retrieval_pool = pd.concat([train_data, valid_data], axis=0)
    retrieval_pool.reset_index(drop=True, inplace=True)
    retrieval_pool.to_pickle(retrieval_pool_path)

    return retrieval_pool


def calculate_similarity(query_features, dataset_features, N, list_columns):
    # compute similarity between query and dataset samples based on matching fields
    result = np.zeros((len(dataset_features), len(query_features)), dtype=int)

    for i, feature in enumerate(query_features):
        if i in list_columns:
            # for list-type features, check the intersections
            result[:, i] = [bool(set(feature) & set(df_feature)) for df_feature in dataset_features[:, i]]
        else:
            # for other features, check for equality
            result[:, i] = (dataset_features[:, i] == feature)

    # calculate the number of matches
    n_values = result.sum(axis=0)

    def f_similarity(n):
        return abs( np.log((N - n + 0.5) / (n + 0.5)))

    similarity = np.dot(result, f_similarity(n_values))

    return similarity


def retrieval_data(retrieval_num, data_path, retrieval_pool_path):
    # retrieval top-N similar UGCs for each query UGC in the pool
    dataset = pd.read_pickle(retrieval_pool_path)  # 检索池（train+valid）
    data = pd.read_pickle(data_path)                # 目标数据（train/valid/test）

    all_features = ['user_id', 'date_posted', 'date_taken', 'date_crawl', 'tags', 'contacts',
                    'photo_count', 'mean_views', 'nouns', 'verbs']
    list_columns = [all_features.index(col) for col in ['tags', 'nouns', 'verbs']]

    dataset_array = dataset[all_features].values
    data_array = data[all_features].values
    N = len(dataset)

    # 提取检索池的image_id，用于精准屏蔽自匹配
    pool_image_ids = dataset['image_id'].values

    retrieved_item_id_list = []
    retrieved_item_similarity_list = []
    retrieved_label_list = []

    for i in tqdm(range(len(data))):
        query_features = data_array[i]
        similarities = calculate_similarity(query_features, dataset_array, N, list_columns)
        
        # 修正自匹配屏蔽逻辑：原代码similarities[i] = 0是错误的（i是data索引，不是dataset索引）
        # 正确逻辑：找到检索池中与当前样本image_id相同的行，置为0
        current_img_id = data.iloc[i]['image_id']
        self_mask = (pool_image_ids == current_img_id)
        if np.any(self_mask):
            similarities[self_mask] = 0

        # 按相似度降序取前K个
        retrieval_indices = np.argsort(similarities)[::-1][:retrieval_num]
        retrieved_items = dataset.iloc[retrieval_indices]

        retrieved_item_id_list.append(retrieved_items['image_id'].tolist())
        retrieved_item_similarity_list.append(similarities[retrieval_indices].tolist())
        retrieved_label_list.append(retrieved_items['label'].tolist())

    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_item_similarity_list
    data['retrieved_label'] = retrieved_label_list
    data.to_pickle(data_path)


def _stack_features(df_split, df_database):
    # helper function to stack features
    # 优化：预构建image_id→特征的字典，避免重复全表扫描（提升效率）
    feature_map = {}
    for idx, row in df_database.iterrows():
        img_id = row['image_id']
        feature_map[img_id] = (
            row['cls_vec'],
            row['mean_pooling_vec'],
            row['merged_text_vec'],
            row['label']
        )

    retrieved_cls_list, retrieved_mean_list, retrieved_text_list, retrieved_label_list = [], [], [], []

    for id_list in tqdm(df_split['retrieved_item_id'], desc="Stacking features"):
        cls_list, mean_list, text_list, label_list = [], [], [], []

        for item_id in id_list:
            if item_id in feature_map:  # 直接查字典，O(1)效率
                cls_v, mean_v, text_v, label_v = feature_map[item_id]
                cls_list.append(cls_v)
                mean_list.append(mean_v)
                text_list.append(text_v)
                label_list.append(label_v)

        retrieved_cls_list.append(cls_list)
        retrieved_mean_list.append(mean_list)
        retrieved_text_list.append(text_list)
        retrieved_label_list.append(label_list)

    df_split['retrieved_visual_feature_embedding_cls'] = retrieved_cls_list
    df_split['retrieved_visual_feature_embedding_mean'] = retrieved_mean_list
    df_split['retrieved_textual_feature_embedding'] = retrieved_text_list
    df_split['retrieved_label_list'] = retrieved_label_list

    return df_split


def stack_retrieved_feature(train_path, valid_path, test_path):
    # stack retrieved features for train, valid, and test sets
    df_train = pd.read_pickle(train_path)
    df_valid = pd.read_pickle(valid_path)
    df_test = pd.read_pickle(test_path)
    df_database = pd.concat([df_train, df_valid, df_test], axis=0).reset_index(drop=True)

    df_train = _stack_features(df_train, df_database)
    df_train.to_pickle(train_path)

    df_valid = _stack_features(df_valid, df_database)
    df_valid.to_pickle(valid_path)

    df_test = _stack_features(df_test, df_database)
    df_test.to_pickle(test_path)


def list2set(path):
    # de-duplicate items in list-type columns
    data = pd.read_pickle(path)
    for col in ['nouns', 'verbs', 'adjectives', 'tags']:
        data[col] = data[col].apply(lambda x: list(set(x)))
    data.to_pickle(path)

    return data

# ====================== 新增：删除重复image_id的核心函数 ======================
def remove_duplicate_image_ids(input_path, output_path=None):
    """
    删除数据集中重复的image_id，仅保留每个ID第一次出现的行（保证可复现）
    :param input_path: 原始数据路径
    :param output_path: 去重后保存路径（None则覆盖原文件）
    :return: 去重后的DataFrame
    """
    data = pd.read_pickle(input_path)
    print(f"\n=== 开始删除重复image_id ===")
    print(f"原始数据行数：{len(data)}")
    print(f"原始唯一image_id数量：{data['image_id'].nunique()}")

    # 去重：按image_id去重，保留第一次出现的行
    data_clean = data.drop_duplicates(subset=['image_id'], keep='first').reset_index(drop=True)
    
    print(f"去重后数据行数：{len(data_clean)}")
    print(f"去重后唯一image_id数量：{data_clean['image_id'].nunique()}")
    print(f"删除的重复行数：{len(data) - len(data_clean)}")

    # 保存去重后的数据
    if output_path is None:
        output_path = input_path
    data_clean.to_pickle(output_path)
    
    return data_clean


def main():
    start_time = time.time()

    dataset_path = r'datasets/ICIP/dataset.pkl'
    train_path = r'datasets/ICIP/train111.pkl'
    valid_path = r'datasets/ICIP/valid111.pkl'
    test_path = r'datasets/ICIP/test111.pkl'
    retrieval_pool_path = r'datasets/ICIP/retrieval_pool.pkl'

    # Step 1: 列表去重（原逻辑）
    list2set(dataset_path)
    print('[0] List columns de-duplicate complete.')

    # Step 2: 新增核心步骤——删除重复的image_id（放在split前，保证后续所有数据干净）
    remove_duplicate_image_ids(dataset_path)
    print('[0.5] Duplicate image_id removed complete.')

    # Step 3: 拆分数据集（基于去重后的干净数据）
    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)
    print('[1] Split dataset complete.')

    # Step 4: 构建检索池
    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)
    print('[2] Create retrieval pool complete.')

    # Step 5: 检索相似样本（修正了自匹配逻辑）
    retrieval_data(500, train_path, retrieval_pool_path)
    retrieval_data(500, valid_path, retrieval_pool_path)
    retrieval_data(500, test_path, retrieval_pool_path)
    print('[3] Retrieval data complete.')

    # Step 6: 特征堆叠（优化了效率）
    stack_retrieved_feature(train_path, valid_path, test_path)
    print('[4] Stack retrieved features complete.')

    # display the runtime
    print(f"\nRuntime: {(time.time() - start_time) / 60:.2f} minutes")


if __name__ == "__main__":
    setproctitle.setproctitle('PRE3_ICIP ')
    main()