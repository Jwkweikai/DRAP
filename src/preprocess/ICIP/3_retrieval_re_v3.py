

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


def retrieval_data_round_two(retrieval_num, data_path, retrieval_pool_path, candidate_multiplier=5):
    """
    终极方案：先通过伪标签距离快速圈定粗排候选，再用特征相似度精排选出最终Top-K。
    既保证了速度，又保证了候选池里的东西都是“分数对口”且“长得最像”的。
    """
    dataset = pd.read_pickle(retrieval_pool_path)
    data = pd.read_pickle(data_path)

    all_features = ['user_id', 'date_posted', 'date_taken', 'date_crawl', 'tags', 'contacts',
                    'photo_count', 'mean_views', 'nouns', 'verbs']
    list_columns = [all_features.index(col) for col in ['tags', 'nouns', 'verbs']]

    dataset_array = dataset[all_features].values
    data_array = data[all_features].values
    
    # 提取池子的真实标签和ID
    pool_true_labels = dataset['label'].values.astype(np.float32)
    pool_image_ids = dataset['image_id'].values

    retrieved_item_id_list = []
    retrieved_item_similarity_list = []
    retrieved_label_list = []
    retrieved_distance_list = [] # 新增：必须记录距离供RRCP_Model使用

    # 设定第一阶段的候选池大小 (比如 500 * 5 = 2500)
    candidate_num = min(retrieval_num * candidate_multiplier, len(dataset))

    for i in tqdm(range(len(data)), desc=f"Dual Retrieval for {data_path.split('/')[-1]}"):
        query_features = data_array[i]
        query_pseudo_label = data.iloc[i]['pseudo_label'] 
        query_img_id = data.iloc[i]['image_id']

        # ==========================================
        # Stage 1: 基于伪标签的粗排 (极速向量化运算)
        # ==========================================
        label_distance = np.abs(pool_true_labels - query_pseudo_label)
        
        # 避免自匹配
        self_mask = (pool_image_ids == query_img_id)
        if np.any(self_mask):
            label_distance[self_mask] = np.inf
            
        # 极速找出距离最小的 candidate_num (2500) 个索引
        candidate_indices = np.argpartition(label_distance, candidate_num)[:candidate_num]

        # ==========================================
        # Stage 2: 基于元数据的精排 (避免语义断层)
        # ==========================================
        candidate_array = dataset_array[candidate_indices]
        
        # 仅对候选样本运行特征相似度函数，计算量骤降！
        candidate_similarities = calculate_similarity(query_features, candidate_array, candidate_num, list_columns)
        
        # 找出特征最相似的前 retrieval_num (500) 个
        best_local_indices = np.argsort(candidate_similarities)[::-1][:retrieval_num]
        
        # 将局部索引映射回全局数据集的真实索引
        final_retrieval_indices = candidate_indices[best_local_indices]

        # 保存结果
        retrieved_items = dataset.iloc[final_retrieval_indices]
        retrieved_item_id_list.append(retrieved_items['image_id'].tolist())
        retrieved_item_similarity_list.append(candidate_similarities[best_local_indices].tolist())
        retrieved_label_list.append(retrieved_items['label'].tolist())
        
        # 记录真实标签与伪标签之间的距离，给 RRCP 模型当 Bias 用
        retrieved_distance_list.append(label_distance[final_retrieval_indices].tolist())

    # 赋值回 DataFrame
    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_item_similarity_list
    data['retrieved_label'] = retrieved_label_list
    data['retrieved_distance'] = retrieved_distance_list # 修复了缺失这个字段的Bug
    data.to_pickle(data_path)

def _stack_features(df_split, df_database):
    # 核心优化：预构建image_id到特征的字典，避免重复全表扫描
    # 步骤1：构建映射字典（image_id → (cls_vec, mean_pooling_vec, merged_text_vec, label)）
    feature_map = {}
    for idx, row in df_database.iterrows():
        img_id = row['image_id']
        feature_map[img_id] = (
            row['cls_vec'],
            row['mean_pooling_vec'],
            row['merged_text_vec'],
            row['label']
        )
    
    # 步骤2：批量查询（仅一层循环）
    retrieved_cls_list, retrieved_mean_list, retrieved_text_list, retrieved_label_list = [], [], [], []
    # 新增：初始化检索距离列表（用于同步过滤无效ID对应的距离）
    retrieved_distance_filtered_list = []
    
    # 遍历：同时获取索引和ID列表，方便读取对应距离
    for idx, id_list in tqdm(enumerate(df_split['retrieved_item_id']), desc="Stacking features", total=len(df_split)):
        cls_list, mean_list, text_list, label_list = [], [], [], []
        # 临时存储当前样本的有效距离
        valid_distances = []
        # 获取当前样本的原始距离列表
        original_distances = df_split.iloc[idx]['retrieved_distance']
        
        # 遍历每个检索ID，同步过滤特征和距离
        for i, item_id in enumerate(id_list):
            if item_id in feature_map:  # 仅处理有效ID
                cls_v, mean_v, text_v, label_v = feature_map[item_id]
                cls_list.append(cls_v)
                mean_list.append(mean_v)
                text_list.append(text_v)
                label_list.append(label_v)
                # 同步保留有效ID对应的距离
                valid_distances.append(original_distances[i])
        
        # 收集结果
        retrieved_cls_list.append(cls_list)
        retrieved_mean_list.append(mean_list)
        retrieved_text_list.append(text_list)
        retrieved_label_list.append(label_list)
        # 收集过滤后的距离（和特征列表长度一致）
        retrieved_distance_filtered_list.append(valid_distances)

    # 赋值回DataFrame：保留原始距离，新增过滤后的距离（可选）
    # 1. 保留原始检索距离（不删除，确保pkl中有这个字段）
    # 2. 新增过滤后的距离字段（和特征列表一一对应）
    df_split['retrieved_visual_feature_embedding_cls'] = retrieved_cls_list
    df_split['retrieved_visual_feature_embedding_mean'] = retrieved_mean_list
    df_split['retrieved_textual_feature_embedding'] = retrieved_text_list
    df_split['retrieved_label_list'] = retrieved_label_list
    df_split['retrieved_distance_filtered'] = retrieved_distance_filtered_list  # 过滤后的距离

    # 关键：确保原始retrieved_distance字段不被覆盖/删除，最终会保存到pkl
    return df_split


def stack_retrieved_feature(train_path, valid_path, test_path):
    # stack retrieved features for train, valid, and test sets
    df_train = pd.read_pickle(train_path)
    df_valid = pd.read_pickle(valid_path)
    df_test = pd.read_pickle(test_path)
    df_database = pd.concat([df_train, df_valid, df_test], axis=0).reset_index(drop=True)

    df_train = _stack_features(df_train, df_database)
    df_train.to_pickle(train_path)  # 保存后，pkl包含retrieved_distance

    df_valid = _stack_features(df_valid, df_database)
    df_valid.to_pickle(valid_path)  # 保存后，pkl包含retrieved_distance

    df_test = _stack_features(df_test, df_database)
    df_test.to_pickle(test_path)    # 保存后，pkl包含retrieved_distance


def list2set(path):
    # de-duplicate items in list-type columns
    data = pd.read_pickle(path)
    for col in ['nouns', 'verbs', 'adjectives', 'tags']:
        data[col] = data[col].apply(lambda x: list(set(x)))
    data.to_pickle(path)

    return data


def main():
    start_time = time.time()

    dataset_path = r'datasets/ICIP/dataset_with_pseudo_label_final.pkl'
    train_path = r'datasets/ICIP/train333_v14.pkl'
    valid_path = r'datasets/ICIP/valid333_v14.pkl'
    test_path = r'datasets/ICIP/test333_v14.pkl'
    retrieval_pool_path = r'datasets/ICIP/retrieval_pool_333_v10.pkl'

    list2set(dataset_path)
    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)
    print('[1] Split dataset complete.')

    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)
    print('[2] Create retrieval pool complete.')

    retrieval_data_round_two(500, train_path, retrieval_pool_path)  # 生成retrieved_distance字段
    retrieval_data_round_two(500, valid_path, retrieval_pool_path)
    retrieval_data_round_two(500, test_path, retrieval_pool_path)
    print('[3] Retrieval data complete.')

    stack_retrieved_feature(train_path, valid_path, test_path)  # 保留retrieved_distance并保存
    print('[4] Stack retrieved features complete.')

    # 验证：打印最终pkl的字段，确认retrieved_distance存在
    test_check = pd.read_pickle(test_path)
    print(f"\n最终test.pkl包含的字段：\n{test_check.columns.tolist()}")
    print(f"示例检索距离：{test_check['retrieved_distance'].iloc[0][:5]}")  # 打印前5个距离值

    # display the runtime
    print(f"\nRuntime: {(time.time() - start_time) / 60:.2f} minutes")


if __name__ == "__main__":
    setproctitle.setproctitle('PRE3_ICIP ')
    main()
