import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from concurrent.futures import ProcessPoolExecutor, as_completed


# 分割数据集为训练、验证、测试集（8:1:1）
def split_and_save_pkl(input_path, train_path, valid_path, test_path):
    dataset = pd.read_pickle(input_path)
    # 先按8:2分割训练集和临时集（临时集后续再分为1:1的验证集和测试集）
    train_data, temp_data = train_test_split(dataset, test_size=0.2, random_state=42)
    valid_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
    
    # 重置索引
    train_data.reset_index(drop=True, inplace=True)
    valid_data.reset_index(drop=True, inplace=True)
    test_data.reset_index(drop=True, inplace=True)
    
    # 保存
    train_data.to_pickle(train_path)
    valid_data.to_pickle(valid_path)
    test_data.to_pickle(test_path)


# 合并训练集和验证集为检索池
def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):
    train_data = pd.read_pickle(train_path)
    valid_data = pd.read_pickle(valid_path)
    retrieval_pool = pd.concat([train_data, valid_data], axis=0)
    retrieval_pool.reset_index(drop=True, inplace=True)
    retrieval_pool.to_pickle(retrieval_pool_path)
    return retrieval_pool


# 单个样本的相似度计算（供并行调用）
def _calculate_single_sample(args):
    query_features, dataset_array, n_values, N_total, id_to_idx, data_image_id = args
    similarities = np.zeros(len(dataset_array))  # 与检索池所有样本的相似度
    
    for f in range(dataset_array.shape[1]):
        # 计算当前特征的匹配矩阵（1表示相同，0表示不同）
        match = (dataset_array[:, f] == query_features[f]).astype(int)
        # 获取检索池中该特征值的出现次数
        feat_values = dataset_array[:, f]
        n = np.array([n_values[f].get(v, 0) for v in feat_values])
        # 累加相似度（按公式计算）
        similarities += match * np.log((N_total - n + 0.5) / (n + 0.5))
    
    # 排除自身匹配（如果当前样本在检索池中）
    pool_idx = id_to_idx.get(data_image_id, -1)
    if pool_idx != -1:
        similarities[pool_idx] = 0
    
    return similarities


# 检索相似样本并添加到数据中（并行版，修正结果提取逻辑）
def retrieval_data(retrieval_num, data_path, retrieval_pool_path, max_workers=None):
    # 加载数据
    dataset = pd.read_pickle(retrieval_pool_path)  # 检索池
    data = pd.read_pickle(data_path)              # 待检索数据
    all_features = ["comment_num", 'user_id', 'taken_timestamp']  # 用于检索的特征
    
    # 转换为numpy数组
    dataset_array = dataset[all_features].values  # 形状：(M, F)，M为检索池大小，F为特征数
    data_array = data[all_features].values        # 形状：(N, F)，N为待检索样本数
    N_total = len(dataset)                        # 检索池总样本数
    
    # 预计算每个特征的取值计数（用于相似度公式）
    n_values = []
    for f in range(dataset_array.shape[1]):
        feat_values = dataset_array[:, f]
        unique, counts = np.unique(feat_values, return_counts=True)
        n_values.append(dict(zip(unique, counts)))
    
    # 构建image_id到检索池索引的映射（用于排除自身匹配）
    id_to_idx = {id_: idx for idx, id_ in enumerate(dataset['image_id'])}
    data_image_ids = data['image_id'].tolist()
    
    # 准备并行任务的参数
    task_args = [
        (data_array[i], dataset_array, n_values, N_total, id_to_idx, data_image_ids[i])
        for i in range(len(data))
    ]
    
    # 并行计算所有样本的相似度
    similarities_list = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_calculate_single_sample, args) for args in task_args]
        # 收集结果（带进度条）
        for future in tqdm(as_completed(futures), total=len(futures), desc="Retrieving"):
            similarities_list.append(future.result())
    
    # 转换为相似度矩阵（N, M）
    similarities = np.vstack(similarities_list)
    
    # 获取Top-K检索结果（按相似度排序）
    top_k_indices = np.argpartition(-similarities, retrieval_num, axis=1)[:, :retrieval_num]
    for i in range(len(data)):
        # 对Top-K结果二次排序（确保严格按相似度降序）
        sim_i = similarities[i, top_k_indices[i]]
        sorted_idx = np.argsort(-sim_i)
        top_k_indices[i] = top_k_indices[i][sorted_idx]
    
    # 提取检索结果的相关信息（修正版：逐个样本处理，确保长度匹配）
    retrieved_item_id_list = []
    retrieved_similarity_list = []
    retrieved_label_list = []
    for i in range(len(data)):
        # 获取当前样本的Top-K索引
        indices = top_k_indices[i]
        # 提取对应的数据
        retrieved = dataset.iloc[indices]
        # 存储结果
        retrieved_item_id_list.append(retrieved['image_id'].tolist())
        retrieved_similarity_list.append(similarities[i, indices].tolist())
        retrieved_label_list.append(retrieved['label'].tolist())
    
    # 赋值（此时列表长度与data一致）
    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_similarity_list
    data['retrieved_label'] = retrieved_label_list
    
    # 保存结果
    data.to_pickle(data_path)


# 单个样本的检索特征提取（供并行调用）
def _process_single_feature(args):
    id_list, id_to_features = args
    current_cls = []
    current_mean = []
    current_text = []
    current_label = []
    for item_id in id_list:
        cls_vec, mean_vec, text_vec, label = id_to_features[item_id]
        current_cls.append(cls_vec)
        current_mean.append(mean_vec)
        current_text.append(text_vec)
        current_label.append(label)
    return current_cls, current_mean, current_text, current_label


# 拼接检索到的特征（并行版）
def stack_retrieved_feature(train_path, valid_path, test_path, max_workers=None):
    # 加载所有数据并构建检索库
    df_train = pd.read_pickle(train_path)
    df_test = pd.read_pickle(test_path)
    df_valid = pd.read_pickle(valid_path)
    df_database = pd.concat([df_train, df_test, df_valid], axis=0).reset_index(drop=True)
    
    # 构建image_id到特征的映射（哈希表，加速查询）
    id_to_features = {
        row['image_id']: (
            row['cls_vec'],
            row['mean_pooling_vec'],
            row['merged_text_vec'],
            row['label']
        ) for _, row in df_database.iterrows()
    }
    
    # 复用函数：处理单个数据集
    def process_dataset(df, desc):
        id_lists = df['retrieved_item_id'].tolist()
        # 准备并行任务参数
        task_args = [(ids, id_to_features) for ids in id_lists]
        
        # 并行处理
        results = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_single_feature, args) for args in task_args]
            for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                results.append(future.result())
        
        # 拆分结果并赋值
        cls_list, mean_list, text_list, label_list = zip(*results)
        df['retrieved_visual_feature_embedding_cls'] = list(cls_list)
        df['retrieved_visual_feature_embedding_mean'] = list(mean_list)
        df['retrieved_textual_feature_embedding'] = list(text_list)
        df['retrieved_label_list'] = list(label_list)
        return df
    
    # 分别处理训练集、测试集、验证集
    df_train = process_dataset(df_train, "Processing train features")
    df_train.to_pickle(train_path)
    
    df_test = process_dataset(df_test, "Processing test features")
    df_test.to_pickle(test_path)
    
    df_valid = process_dataset(df_valid, "Processing valid features")
    df_valid.to_pickle(valid_path)


if __name__ == "__main__":
    # 路径配置
    dataset_path = r'datasets/INS/dataset.pkl'
    train_path = r'datasets/INS_v1/train.pkl'
    valid_path = r'datasets/INS_v1/valid.pkl'
    test_path = r'datasets/INS_v1/test.pkl'
    retrieval_pool_path = r'datasets/INS_v1/retrieval_pool.pkl'
    
    # 设置最大并行进程数（根据CPU核心数调整）
    max_workers = 15  # 例如8核CPU
    
    # 步骤1：分割数据集
    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)
    print('Split dataset done!')
    
    # 步骤2：创建检索池
    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)
    print('Create retrieval pool done!')
    
    # 步骤3：检索相似样本
    retrieval_data(500, train_path, retrieval_pool_path, max_workers=max_workers)
    retrieval_data(500, valid_path, retrieval_pool_path, max_workers=max_workers)
    retrieval_data(500, test_path, retrieval_pool_path, max_workers=max_workers)
    print('Retrieval done!')
    
    # 步骤4：拼接检索到的特征
    stack_retrieved_feature(train_path, valid_path, test_path, max_workers=max_workers)
    print('Stack retrieved feature done!')