# import time
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from tqdm import tqdm
# import setproctitle

# def split_and_save_pkl(input_path, train_path, valid_path, test_path):
#     """ 将数据集划分为训练/验证/测试集 """
#     dataset = pd.read_pickle(input_path)
#     train_data, valid_data = train_test_split(dataset, test_size=0.2, random_state=42)
#     valid_data, test_data = train_test_split(valid_data, test_size=0.5, random_state=42)

#     for df in [train_data, valid_data, test_data]:
#         df.reset_index(drop=True, inplace=True)

#     train_data.to_pickle(train_path)
#     valid_data.to_pickle(valid_path)
#     test_data.to_pickle(test_path)

# def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):
#     """ 合并训练集和验证集作为检索池 """
#     train_data = pd.read_pickle(train_path)
#     valid_data = pd.read_pickle(valid_path)
#     retrieval_pool = pd.concat([train_data, valid_data], axis=0).reset_index(drop=True)
#     retrieval_pool.to_pickle(retrieval_pool_path)
#     return retrieval_pool

# def calculate_similarity(match_matrix, N):
#     """ 基于稀有度加权的特征相似度计算 (IDF逻辑) """
#     n_values = match_matrix.sum(axis=0)
#     # 计算稀有度权重：匹配越少的特征权重越高
#     # 使用 np.abs(np.log(...)) 确保权重为正且具有区分度
#     weights = np.abs(np.log((N - n_values + 0.5) / (n_values + 0.5)))
#     return np.dot(match_matrix, weights)

# def retrieval_data_round_two(retrieval_num, data_path, retrieval_pool_path, candidate_multiplier=20):
#     """
#     两阶段检索核心函数：
#     Stage 1: 伪标签粗排 (选出 candidate_num 个候选，如 10,000 个)
#     Stage 2: 特征码精排 + 热度距离保序
#     """
#     dataset = pd.read_pickle(retrieval_pool_path)
#     data = pd.read_pickle(data_path)

#     # 精排特征：作者ID、评论数、发布时间戳
#     all_features = ['user_id', 'taken_timestamp']
#     dataset_array = dataset[all_features].values
#     data_array = data[all_features].values
    
#     pool_true_labels = dataset['label'].values.astype(np.float32)
#     pool_image_ids = dataset['image_id'].values

#     retrieved_item_id_list = []
#     retrieved_item_similarity_list = []
#     retrieved_label_list = []
#     retrieved_distance_list = []

#     # 设定粗排候选规模 (500 * 20 = 10,000)
#     candidate_num = min(retrieval_num * candidate_multiplier, len(dataset))

#     for i in tqdm(range(len(data)), desc=f"Dual Retrieval [{data_path.split('/')[-1]}]"):
#         query_features = data_array[i]
#         query_pseudo_label = data.iloc[i]['pseudo_label'] 
#         query_img_id = data.iloc[i]['image_id']

#         # --- Stage 1: 基于伪标签的粗排 ---
#         label_distance = np.abs(pool_true_labels - query_pseudo_label)
        
#         # 避免自匹配
#         self_mask = (pool_image_ids == query_img_id)
#         if np.any(self_mask):
#             label_distance[self_mask] = np.inf
            
#         # 选出距离最近的 10,000 个索引 (不完全排序以提升速度)
#         candidate_indices = np.argpartition(label_distance, candidate_num)[:candidate_num]

#         # --- Stage 2: 特征精排 + 热度保序 ---
#         candidate_array = dataset_array[candidate_indices]
        
#         # 1. 计算特征匹配矩阵 [10000, 3]
#         match_matrix = (candidate_array == query_features).astype(int)
        
#         # 2. 计算特征相似度得分
#         feature_scores = calculate_similarity(match_matrix, candidate_num)
        
#         # 3. 核心创新：引入极微小的热度保序偏置 (Heat Bias)
#         # 当特征得分相同时，距离越小的样本热度偏置越大，从而排在前面
#         heat_bias = (1.0 / (label_distance[candidate_indices] + 1.0)) * 1e-6
        
#         # 最终综合得分
#         final_scores = feature_scores + heat_bias
        
#         # 4. 获取最终 Top-K
#         best_local_indices = np.argsort(final_scores)[::-1][:retrieval_num]
#         final_retrieval_indices = candidate_indices[best_local_indices]

#         # --- 收集结果 ---
#         retrieved_items = dataset.iloc[final_retrieval_indices]
#         retrieved_item_id_list.append(retrieved_items['image_id'].tolist())
#         retrieved_item_similarity_list.append(final_scores[best_local_indices].tolist())
#         retrieved_label_list.append(retrieved_items['label'].tolist())
#         retrieved_distance_list.append(label_distance[final_retrieval_indices].tolist())

#     # 存入 DataFrame
#     data['retrieved_item_id'] = retrieved_item_id_list
#     data['retrieved_item_similarity'] = retrieved_item_similarity_list
#     data['retrieved_label'] = retrieved_label_list
#     data['retrieved_distance'] = retrieved_distance_list 
#     data.to_pickle(data_path)

# def _stack_features(df_split, df_database):
#     """ 将检索到的样本特征（向量等）拼接到主表中 """
#     feature_map = {}
#     for _, row in df_database.iterrows():
#         feature_map[row['image_id']] = (
#             row['cls_vec'], row['mean_pooling_vec'], row['merged_text_vec'], row['label']
#         )
    
#     res_keys = ['visual_cls', 'visual_mean', 'textual', 'label_list', 'distance_filtered']
#     res_lists = {k: [] for k in res_keys}
    
#     for idx, id_list in tqdm(enumerate(df_split['retrieved_item_id']), desc="Stacking", total=len(df_split)):
#         temp_data = {k: [] for k in res_keys}
#         original_distances = df_split.iloc[idx]['retrieved_distance']
        
#         for i, item_id in enumerate(id_list):
#             if item_id in feature_map:
#                 f = feature_map[item_id]
#                 temp_data['visual_cls'].append(f[0])
#                 temp_data['visual_mean'].append(f[1])
#                 temp_data['textual'].append(f[2])
#                 temp_data['label_list'].append(f[3])
#                 temp_data['distance_filtered'].append(original_distances[i])
        
#         for k in res_keys:
#             res_lists[k].append(temp_data[k])

#     df_split['retrieved_visual_feature_embedding_cls'] = res_lists['visual_cls']
#     df_split['retrieved_visual_feature_embedding_mean'] = res_lists['visual_mean']
#     df_split['retrieved_textual_feature_embedding'] = res_lists['textual']
#     df_split['retrieved_label_list'] = res_lists['label_list']
#     df_split['retrieved_distance_filtered'] = res_lists['distance_filtered']
#     return df_split

# def stack_retrieved_feature(train_path, valid_path, test_path):
#     df_train = pd.read_pickle(train_path)
#     df_valid = pd.read_pickle(valid_path)
#     df_test = pd.read_pickle(test_path)
#     df_database = pd.concat([df_train, df_valid, df_test], axis=0).reset_index(drop=True)

#     df_train = _stack_features(df_train, df_database)
#     df_train.to_pickle(train_path)
#     df_valid = _stack_features(df_valid, df_database)
#     df_valid.to_pickle(valid_path)
#     df_test = _stack_features(df_test, df_database)
#     df_test.to_pickle(test_path)

# def main():
#     start_time = time.time()
#     setproctitle.setproctitle('INS_Dual_Retrieval_v15')

#     # 路径配置
#     dataset_path = r'datasets/INS/dataset_with_pseudo_label_final.pkl'
#     train_path = r'datasets/INS/train_v15.pkl'
#     valid_path = r'datasets/INS/valid_v15.pkl'
#     test_path = r'datasets/INS/test_v15.pkl'
#     retrieval_pool_path = r'datasets/INS/retrieval_pool_v15.pkl'

#     print('[1] Splitting dataset...')
#     split_and_save_pkl(dataset_path, train_path, valid_path, test_path)

#     print('[2] Creating retrieval pool...')
#     create_retrieval_pool(train_path, valid_path, retrieval_pool_path)

#     print('[3] Running Dual-stage Retrieval (Candidate Pool = 10,000)...')
#     # 使用 multiplier=20 达到 10,000 候选规模
#     retrieval_data_round_two(500, train_path, retrieval_pool_path, candidate_multiplier=60)
#     retrieval_data_round_two(500, valid_path, retrieval_pool_path, candidate_multiplier=60)
#     retrieval_data_round_two(500, test_path, retrieval_pool_path, candidate_multiplier=60)

#     print('[4] Stacking features...')
#     stack_retrieved_feature(train_path, valid_path, test_path)

#     # 验证最终字段
#     test_check = pd.read_pickle(test_path)
#     print(f"\nSuccess! Final columns:\n{test_check.columns.tolist()}")
#     print(f"Runtime: {(time.time() - start_time) / 60:.2f} minutes")

# if __name__ == "__main__":
#     main()
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import setproctitle

# --------------------------------------------------------
# 辅助函数
# --------------------------------------------------------
def split_and_save_pkl(input_path, train_path, valid_path, test_path):
    """ 将数据集划分为训练/验证/测试集 """
    dataset = pd.read_pickle(input_path)
    train_data, valid_data = train_test_split(dataset, test_size=0.2, random_state=42)
    valid_data, test_data = train_test_split(valid_data, test_size=0.5, random_state=42)

    for df in [train_data, valid_data, test_data]:
        df.reset_index(drop=True, inplace=True)

    train_data.to_pickle(train_path)
    valid_data.to_pickle(valid_path)
    test_data.to_pickle(test_path)

def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):
    """ 合并训练集和验证集作为检索池 """
    train_data = pd.read_pickle(train_path)
    valid_data = pd.read_pickle(valid_path)
    retrieval_pool = pd.concat([train_data, valid_data], axis=0).reset_index(drop=True)
    retrieval_pool.to_pickle(retrieval_pool_path)
    return retrieval_pool

def calculate_similarity(match_matrix, N):
    """ 基于稀有度加权的特征相似度计算 (IDF逻辑) """
    n_values = match_matrix.sum(axis=0)
    # 权重公式：log((N-n+0.5)/(n+0.5))，增加对稀有特征（如特定作者）的关注
    weights = np.abs(np.log((N - n_values + 0.5) / (n_values + 0.5)))
    return np.dot(match_matrix, weights)

# --------------------------------------------------------
# 核心检索函数：增加了时间分桶逻辑
# --------------------------------------------------------
def retrieval_data_round_two(retrieval_num, data_path, retrieval_pool_path, candidate_multiplier=20, time_scale='day'):
    """
    两阶段检索核心函数：
    time_scale: 'day' (按天匹配), 'hour' (按小时匹配), 'none' (原始秒级匹配)
    """
    dataset = pd.read_pickle(retrieval_pool_path)
    data = pd.read_pickle(data_path)

    # --- 时间放宽逻辑 ---
    if time_scale == 'day':
        bucket_size = 86400  # 24小时
    elif time_scale == 'hour':
        bucket_size = 3600   # 1小时
    else:
        bucket_size = 1      # 原始秒级

    # 在检索前，将时间戳转换成“时间桶”
    dataset['time_bucket'] = (dataset['taken_timestamp'] // bucket_size).astype(int)
    data['time_bucket'] = (data['taken_timestamp'] // bucket_size).astype(int)

    # 精排特征：作者ID、时间桶
    all_features = ['user_id', 'time_bucket']
    dataset_array = dataset[all_features].values
    data_array = data[all_features].values
    
    pool_true_labels = dataset['label'].values.astype(np.float32)
    pool_image_ids = dataset['image_id'].values

    retrieved_item_id_list = []
    retrieved_item_similarity_list = []
    retrieved_label_list = []
    retrieved_distance_list = []

    # 设定粗排候选规模
    candidate_num = min(retrieval_num * candidate_multiplier, len(dataset))

    for i in tqdm(range(len(data)), desc=f"Dual Retrieval [{data_path.split('/')[-1]}] (Scale:{time_scale})"):
        query_features = data_array[i]
        query_pseudo_label = data.iloc[i]['pseudo_label'] 
        query_img_id = data.iloc[i]['image_id']

        # --- Stage 1: 基于伪标签的粗排 ---
        label_distance = np.abs(pool_true_labels - query_pseudo_label)
        
        # 避免自匹配
        self_mask = (pool_image_ids == query_img_id)
        if np.any(self_mask):
            label_distance[self_mask] = np.inf
            
        candidate_indices = np.argpartition(label_distance, candidate_num)[:candidate_num]

        # --- Stage 2: 特征精排 (此时时间已放宽) ---
        candidate_array = dataset_array[candidate_indices]
        
        # 计算特征匹配矩阵 [10000, 2]
        match_matrix = (candidate_array == query_features).astype(int)
        
        # 计算特征相似度得分
        feature_scores = calculate_similarity(match_matrix, candidate_num)
        
        # 引入热度保序偏置 (当特征完全一样时，优先选热度距离最近的)
        heat_bias = (1.0 / (label_distance[candidate_indices] + 1.0)) * 1e-6
        final_scores = feature_scores + heat_bias
        
        # 获取 Top-K
        best_local_indices = np.argsort(final_scores)[::-1][:retrieval_num]
        final_retrieval_indices = candidate_indices[best_local_indices]

        # 收集结果
        retrieved_items = dataset.iloc[final_retrieval_indices]
        retrieved_item_id_list.append(retrieved_items['image_id'].tolist())
        retrieved_item_similarity_list.append(final_scores[best_local_indices].tolist())
        retrieved_label_list.append(retrieved_items['label'].tolist())
        retrieved_distance_list.append(label_distance[final_retrieval_indices].tolist())

    # 存入 DataFrame
    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_item_similarity_list
    data['retrieved_label'] = retrieved_label_list
    data['retrieved_distance'] = retrieved_distance_list 
    data.to_pickle(data_path)

# --------------------------------------------------------
# 特征堆叠逻辑
# --------------------------------------------------------
def _stack_features(df_split, df_database):
    feature_map = {}
    for _, row in df_database.iterrows():
        feature_map[row['image_id']] = (
            row['cls_vec'], row['mean_pooling_vec'], row['merged_text_vec'], row['label']
        )
    
    res_keys = ['visual_cls', 'visual_mean', 'textual', 'label_list', 'distance_filtered']
    res_lists = {k: [] for k in res_keys}
    
    for idx, id_list in tqdm(enumerate(df_split['retrieved_item_id']), desc="Stacking", total=len(df_split)):
        temp_data = {k: [] for k in res_keys}
        original_distances = df_split.iloc[idx]['retrieved_distance']
        
        for i, item_id in enumerate(id_list):
            if item_id in feature_map:
                f = feature_map[item_id]
                temp_data['visual_cls'].append(f[0])
                temp_data['visual_mean'].append(f[1])
                temp_data['textual'].append(f[2])
                temp_data['label_list'].append(f[3])
                temp_data['distance_filtered'].append(original_distances[i])
        
        for k in res_keys:
            res_lists[k].append(temp_data[k])

    df_split['retrieved_visual_feature_embedding_cls'] = res_lists['visual_cls']
    df_split['retrieved_visual_feature_embedding_mean'] = res_lists['visual_mean']
    df_split['retrieved_textual_feature_embedding'] = res_lists['textual']
    df_split['retrieved_label_list'] = res_lists['label_list']
    df_split['retrieved_distance_filtered'] = res_lists['distance_filtered']
    return df_split

def stack_retrieved_feature(train_path, valid_path, test_path):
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

# --------------------------------------------------------
# Main
# --------------------------------------------------------
def main():
    start_time = time.time()
    setproctitle.setproctitle('INS_Dual_Retrieval_DayScale')

    dataset_path = r'datasets/INS/dataset_with_pseudo_label_final.pkl'
    train_path = r'datasets/INS/train_v14_test.pkl'
    valid_path = r'datasets/INS/valid_v14_test.pkl'
    test_path = r'datasets/INS/test_v14_test.pkl'
    retrieval_pool_path = r'datasets/INS/retrieval_pool_v14_test.pkl'

    print('[1] Splitting dataset...')
    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)

    print('[2] Creating retrieval pool...')
    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)

    print('[3] Running Dual-stage Retrieval (Time Scale: DAY)...')
    # 增加候选池倍数，确保在“同一天”里有足够多的候选者
    retrieval_data_round_two(500, train_path, retrieval_pool_path, candidate_multiplier=40, time_scale='day')
    retrieval_data_round_two(500, valid_path, retrieval_pool_path, candidate_multiplier=40, time_scale='day')
    retrieval_data_round_two(500, test_path, retrieval_pool_path, candidate_multiplier=40, time_scale='day')

    print('[4] Stacking features...')
    stack_retrieved_feature(train_path, valid_path, test_path)

    print(f"Success! Runtime: {(time.time() - start_time) / 60:.2f} minutes")

if __name__ == "__main__":
    main()