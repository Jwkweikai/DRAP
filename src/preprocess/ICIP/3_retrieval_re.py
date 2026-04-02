# import time

# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from tqdm import tqdm
# import setproctitle

# def split_and_save_pkl(input_path, train_path, valid_path, test_path):
#     # split the dataset into train/validation/test sets and save them as pickle files
#     dataset = pd.read_pickle(input_path)

#     train_data, valid_data = train_test_split(dataset, test_size=0.2, random_state=42)
#     valid_data, test_data = train_test_split(valid_data, test_size=0.5, random_state=42)

#     train_data.reset_index(drop=True, inplace=True)
#     valid_data.reset_index(drop=True, inplace=True)
#     test_data.reset_index(drop=True, inplace=True)

#     train_data.to_pickle(train_path)
#     valid_data.to_pickle(valid_path)
#     test_data.to_pickle(test_path)


# def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):
#     # merge train and validation data to form a retrieval pool
#     train_data = pd.read_pickle(train_path)
#     valid_data = pd.read_pickle(valid_path)

#     retrieval_pool = pd.concat([train_data, valid_data], axis=0)
#     retrieval_pool.reset_index(drop=True, inplace=True)
#     retrieval_pool.to_pickle(retrieval_pool_path)

#     return retrieval_pool


# def calculate_similarity(query_features, dataset_features, N, list_columns):
#     # compute similarity between query and dataset samples based on matching fields
#     result = np.zeros((len(dataset_features), len(query_features)), dtype=int)

#     for i, feature in enumerate(query_features):
#         if i in list_columns:
#             # for list-type features, check the intersections
#             result[:, i] = [bool(set(feature) & set(df_feature)) for df_feature in dataset_features[:, i]]
#         else:
#             # for other features, check for equality
#             result[:, i] = (dataset_features[:, i] == feature)

#     # calculate the number of matches
#     n_values = result.sum(axis=0)

#     def f_similarity(n):
#         return abs( np.log((N - n + 0.5) / (n + 0.5)))

#     similarity = np.dot(result, f_similarity(n_values))

#     return similarity


# def retrieval_data(retrieval_num, data_path, retrieval_pool_path):
#     # 核心修改：用目标帖子的伪标签，检索训练集（检索池）中真实标签最接近的前K个帖子
#     dataset = pd.read_pickle(retrieval_pool_path)  # 检索池=训练集+验证集（含真实label）
#     data = pd.read_pickle(data_path)                # 目标数据（含pseudo_label）

#     # 1. 提取检索池的核心数据（真实label + image_id）
#     pool_image_ids = dataset['image_id'].values
#     pool_true_labels = dataset['label'].values.astype(np.float32)  # 真实标签转为浮点型

#     retrieved_item_id_list = []
#     retrieved_item_similarity_list = []
#     retrieved_label_list = []

#     for i in tqdm(range(len(data))):
#         # 2. 获取当前目标帖子的伪标签
#         query_pseudo_label = data.iloc[i]['pseudo_label']
        
#         # 3. 计算伪标签与检索池真实标签的距离（绝对值越小越相似）
#         distance = np.abs(pool_true_labels - query_pseudo_label)
#         # 转为相似度得分（负值：方便降序排序，距离越小得分越高）
#         similarity = -distance

#         # 4. 避免自匹配（如果当前样本在检索池中，将其相似度置为负无穷）
#         current_img_id = data.iloc[i]['image_id']
#         self_mask = (pool_image_ids == current_img_id)
#         if np.any(self_mask):
#             similarity[self_mask] = -np.inf

#         # 5. 按相似度降序取前K个
#         retrieval_indices = np.argsort(similarity)[::-1][:retrieval_num]

#         # 6. 收集检索结果（保持原输出格式，兼容后续流程）
#         retrieved_item_id_list.append(pool_image_ids[retrieval_indices].tolist())
#         retrieved_item_similarity_list.append(similarity[retrieval_indices].tolist())
#         retrieved_label_list.append(pool_true_labels[retrieval_indices].tolist())

#     # 7. 保存结果到原数据文件（结构和原逻辑完全一致）
#     data['retrieved_item_id'] = retrieved_item_id_list
#     data['retrieved_item_similarity'] = retrieved_item_similarity_list
#     data['retrieved_label'] = retrieved_label_list
#     data.to_pickle(data_path)

# def _stack_features(df_split, df_database):
#     # 核心优化：预构建image_id到特征的字典，避免重复全表扫描
#     # 步骤1：构建映射字典（image_id → (cls_vec, mean_pooling_vec, merged_text_vec, label)）
#     feature_map = {}
#     for idx, row in df_database.iterrows():
#         img_id = row['image_id']
#         feature_map[img_id] = (
#             row['cls_vec'],
#             row['mean_pooling_vec'],
#             row['merged_text_vec'],
#             row['label']
#         )
    
#     # 步骤2：批量查询（仅一层循环）
#     retrieved_cls_list, retrieved_mean_list, retrieved_text_list, retrieved_label_list = [], [], [], []
#     for id_list in tqdm(df_split['retrieved_item_id'], desc="Stacking features"):
#         cls_list, mean_list, text_list, label_list = [], [], [], []
#         for item_id in id_list:
#             if item_id in feature_map:  # 直接查字典，O(1)时间
#                 cls_v, mean_v, text_v, label_v = feature_map[item_id]
#                 cls_list.append(cls_v)
#                 mean_list.append(mean_v)
#                 text_list.append(text_v)
#                 label_list.append(label_v)
#         # 收集结果
#         retrieved_cls_list.append(cls_list)
#         retrieved_mean_list.append(mean_list)
#         retrieved_text_list.append(text_list)
#         retrieved_label_list.append(label_list)

#     # 赋值回DataFrame
#     df_split['retrieved_visual_feature_embedding_cls'] = retrieved_cls_list
#     df_split['retrieved_visual_feature_embedding_mean'] = retrieved_mean_list
#     df_split['retrieved_textual_feature_embedding'] = retrieved_text_list
#     df_split['retrieved_label_list'] = retrieved_label_list

#     return df_split


# def stack_retrieved_feature(train_path, valid_path, test_path):
#     # stack retrieved features for train, valid, and test sets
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


# def list2set(path):
#     # de-duplicate items in list-type columns
#     data = pd.read_pickle(path)
#     for col in ['nouns', 'verbs', 'adjectives', 'tags']:
#         data[col] = data[col].apply(lambda x: list(set(x)))
#     data.to_pickle(path)

#     return data


# def main():
#     start_time = time.time()

#     dataset_path = r'datasets/ICIP/dataset_with_pseudo_label_final.pkl'
#     train_path = r'datasets/ICIP/train333_v2.pkl'
#     valid_path = r'datasets/ICIP/valid333_v2.pkl'
#     test_path = r'datasets/ICIP/test333_v2.pkl'
#     retrieval_pool_path = r'datasets/ICIP/retrieval_pool_333_v2.pkl'

#     list2set(dataset_path)
#     split_and_save_pkl(dataset_path, train_path, valid_path, test_path)
#     print('[1] Split dataset complete.')

#     create_retrieval_pool(train_path, valid_path, retrieval_pool_path)
#     print('[2] Create retrieval pool complete.')

#     retrieval_data(500, train_path, retrieval_pool_path)
#     retrieval_data(500, valid_path, retrieval_pool_path)
#     retrieval_data(500, test_path, retrieval_pool_path)
#     print('[3] Retrieval data complete.')

#     stack_retrieved_feature(train_path, valid_path, test_path)
#     print('[4] Stack retrieved features complete.')

#     # display the runtime
#     print(f"Runtime: {(time.time() - start_time) / 60:.2f} minutes")


# if __name__ == "__main__":
#     setproctitle.setproctitle('PRE3_ICIP_jingweikai ')
#     main()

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




# def retrieval_data(retrieval_num, data_path, retrieval_pool_path):
#     # 核心修改：用目标帖子的伪标签，检索训练集（检索池）中伪标签最接近的前K个帖子
#     dataset = pd.read_pickle(retrieval_pool_path)  # 检索池=训练集+验证集（含pseudo_label）
#     data = pd.read_pickle(data_path)                # 目标数据（含pseudo_label）

#     # 1. 提取检索池的核心数据（伪标签 + image_id）【核心修改1：从true_label换成pseudo_label】
#     pool_image_ids = dataset['image_id'].values
#     # 检索池用伪标签替代真实标签
#     pool_pseudo_labels = dataset['pseudo_label'].values.astype(np.float32)  

#     retrieved_item_id_list = []
#     retrieved_item_similarity_list = []
#     retrieved_label_list = []  # 注意：现在这个字段存的是检索池的伪标签（保持字段名兼容）
#     retrieved_distance_list = []

#     for i in tqdm(range(len(data))):
#         # 2. 获取当前目标帖子的伪标签（这部分逻辑不变）
#         query_pseudo_label = data.iloc[i]['pseudo_label']
        
#         # 3. 计算伪标签与检索池伪标签的距离（绝对值越小越相似）【核心修改2：对比的是伪标签】
#         distance = np.abs(pool_pseudo_labels - query_pseudo_label)
#         similarity = -distance  # 负值：方便降序排序，距离越小得分越高

#         # 4. 避免自匹配（逻辑不变，保证检索结果不含自身）
#         current_img_id = data.iloc[i]['image_id']
#         self_mask = (pool_image_ids == current_img_id)
#         if np.any(self_mask):
#             similarity[self_mask] = -np.inf
#             distance[self_mask] = np.inf

#         # 5. 按相似度降序取前K个（逻辑不变）
#         retrieval_indices = np.argsort(similarity)[::-1][:retrieval_num]

#         # 6. 收集检索结果（注意retrieved_label现在是检索池的伪标签）
#         retrieved_item_id_list.append(pool_image_ids[retrieval_indices].tolist())
#         retrieved_item_similarity_list.append(similarity[retrieval_indices].tolist())
#         # 核心修改3：存储检索池的伪标签（而非真实标签）
#         retrieved_label_list.append(pool_pseudo_labels[retrieval_indices].tolist())
#         retrieved_distance_list.append(distance[retrieval_indices].tolist())

#     # 7. 保存结果（字段名完全不变，兼容后续流程）
#     data['retrieved_item_id'] = retrieved_item_id_list
#     data['retrieved_item_similarity'] = retrieved_item_similarity_list
#     data['retrieved_label'] = retrieved_label_list  # 现在该字段值为检索池的伪标签
#     data['retrieved_distance'] = retrieved_distance_list
#     data.to_pickle(data_path)

def retrieval_data(retrieval_num, data_path, retrieval_pool_path):
    """
    基于真实标签进行检索：用目标帖子的真实标签，从检索池中检索标签最接近的前K个帖子。
    Args:
        retrieval_num: 检索数量
        data_path: 目标数据（需包含 'label' 真实标签）
        retrieval_pool_path: 检索池数据（需包含 'label' 真实标签）
    """
    dataset = pd.read_pickle(retrieval_pool_path)  # 检索池（训练集+验证集）
    data = pd.read_pickle(data_path)                # 目标数据

    # 提取检索池的核心数据：image_id 和 真实标签
    pool_image_ids = dataset['image_id'].values
    pool_true_labels = dataset['label'].values.astype(np.float32)  # 改为真实标签列

    retrieved_item_id_list = []
    retrieved_item_similarity_list = []
    retrieved_label_list = []      # 存储检索池的真实标签
    retrieved_distance_list = []

    for i in tqdm(range(len(data))):
        # 获取当前目标样本的伪标签
        query_pseudo_label = data.iloc[i]['pseudo_label']  # 改为真实标签

        # 计算真实标签与检索池标签的距离（绝对值越小越相似）
        distance = np.abs(pool_true_labels - query_pseudo_label)
        similarity = -distance  # 负值：方便降序排序

        # 避免自匹配
        current_img_id = data.iloc[i]['image_id']
        self_mask = (pool_image_ids == current_img_id)
        if np.any(self_mask):
            similarity[self_mask] = -np.inf
            distance[self_mask] = np.inf

        # 取前K个
        retrieval_indices = np.argsort(similarity)[::-1][:retrieval_num]

        # 收集结果
        retrieved_item_id_list.append(pool_image_ids[retrieval_indices].tolist())
        retrieved_item_similarity_list.append(similarity[retrieval_indices].tolist())
        retrieved_label_list.append(pool_true_labels[retrieval_indices].tolist())  # 真实标签
        retrieved_distance_list.append(distance[retrieval_indices].tolist())

    # 保存结果（字段名不变，但内容变为真实标签）
    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_item_similarity_list
    data['retrieved_label'] = retrieved_label_list   # 现在存储的是真实标签
    data['retrieved_distance'] = retrieved_distance_list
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
    train_path = r'datasets/ICIP/train333_v13.pkl'
    valid_path = r'datasets/ICIP/valid333_v13.pkl'
    test_path = r'datasets/ICIP/test333_v13.pkl'
    retrieval_pool_path = r'datasets/ICIP/retrieval_pool_333_v10.pkl'

    list2set(dataset_path)
    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)
    print('[1] Split dataset complete.')

    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)
    print('[2] Create retrieval pool complete.')

    retrieval_data(500, train_path, retrieval_pool_path)  # 生成retrieved_distance字段
    retrieval_data(500, valid_path, retrieval_pool_path)
    retrieval_data(500, test_path, retrieval_pool_path)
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
    setproctitle.setproctitle('PRE3_ICIP')
    main()
