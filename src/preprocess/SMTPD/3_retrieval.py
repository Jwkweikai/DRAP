import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split


# 分割数据集训练，验证，测试8：1：1
def split_and_save_pkl(input_path, train_path, valid_path, test_path):

    dataset = pd.read_pickle(input_path)

    train_data, valid_data = train_test_split(dataset, test_size=0.2, random_state=42)
    valid_data, test_data = train_test_split(valid_data, test_size=0.5, random_state=42)

    train_data.reset_index(drop=True, inplace=True)
    valid_data.reset_index(drop=True, inplace=True)
    test_data.reset_index(drop=True, inplace=True)

    train_data.to_pickle(train_path)
    valid_data.to_pickle(valid_path)
    test_data.to_pickle(test_path)

# 合并训练集和验证集为检索池，垂直拼接
def create_retrieval_pool(train_path, valid_path, retrieval_pool_path):

    train_data = pd.read_pickle(train_path)
    valid_data = pd.read_pickle(valid_path)

    retrieval_pool = pd.concat([train_data, valid_data], axis=0)
    retrieval_pool.reset_index(drop=True, inplace=True)

    retrieval_pool.to_pickle(retrieval_pool_path)

    return retrieval_pool

# 计算每个特征值出现的次数
def calculate_similarity(all_retrieval_result, N):
    
    n_values = all_retrieval_result.sum(axis=0)#每个特征的权重，相同是1，不同是0，然后求和

    def f_similarity(n):
        # 计算相似度
        return np.log((N - n + 0.5) / (n + 0.5))

    # 计算相似度
    similarity = np.dot(all_retrieval_result, f_similarity(n_values))
    return similarity

# 记录"user_id",'user_subscribers', 'video_duration', 'title_length', 'tag_num', 'desc_length'相似度最高的帖子的
# 【retrieved_item_id】【retrieved_item_similarity】【retrieved_label】
# 【retrieved_visual_feature_embedding_cls】【retrieved_visual_feature_embedding_mean】【retrieved_textual_feature_embedding】
   
def retrieval_data(retrieval_num, data_path, retrieval_pool_path):

    dataset = pd.read_pickle(retrieval_pool_path)
    data = pd.read_pickle(data_path)

    # 获取所有特征列 (确保 relation_code 在这里)
    all_features = ["user_subscribers", 'user_id', 'video_duration']

    # 转换为 Numpy 数组，以便进行高效的向量化操作
    dataset_array = dataset[all_features].values
    data_array = data[all_features].values

    # 计算数据集大小
    N = len(dataset)

    # 存储检索结果的列表
    retrieved_item_id_list = []
    retrieved_item_similarity_list = []
    retrieved_label_list = []
    
    # [新增 1] 初始化 relation_code 列表
    retrieved_relation_code_list = []

    # 遍历待检索数据
    for i in tqdm(range(len(data))):
        # 获取查询特征向量
        query_features = data_array[i]

        # 计算相似度
        similarities = calculate_similarity((dataset_array == query_features).astype(int), N)

        # 将自身相似度置为0
        similarities[i] = 0

        # 获取相似度排序后的索引
        retrieval_indices = np.argsort(similarities)[::-1][:retrieval_num]
        retrieved_items = dataset.iloc[retrieval_indices]

        # 提取检索结果的相关信息，并存储到列表中
        retrieved_item_id_list.append(retrieved_items['image_id'].tolist())
        retrieved_item_similarity_list.append(similarities[retrieval_indices].tolist())
        retrieved_label_list.append(retrieved_items['label'].tolist())
        
        # [新增 2] 提取 relation_code
        retrieved_relation_code_list.append(retrieved_items['relation_code'].tolist())

    # 将检索结果存储到待检索数据中
    data['retrieved_item_id'] = retrieved_item_id_list
    data['retrieved_item_similarity'] = retrieved_item_similarity_list
    data['retrieved_label'] = retrieved_label_list
    
    # [新增 3] 保存到 DataFrame
    data['retrieved_relation_code_list'] = retrieved_relation_code_list

    # 存储结果到文件
    data.to_pickle(data_path)


def stack_retrieved_feature(train_path, valid_path, test_path):
    df_train = pd.read_pickle(train_path)
    df_test = pd.read_pickle(test_path)
    df_valid = pd.read_pickle(valid_path)
    
    # 合并数据库
    df_database = pd.concat([df_train, df_test, df_valid], axis=0)
    df_database.reset_index(drop=True, inplace=True)
    
    # 建立 image_id -> 索引 的字典，查找 O(1)
    id2index = {img_id: idx for idx, img_id in enumerate(df_database['image_id'])}

    # 定义一个函数处理每个数据集
    def process(df, path):
        retrieved_visual_feature_embedding_cls_list = []
        retrieved_visual_feature_embedding_mean_list = []
        retrieved_textual_feature_embedding_list = []
        retrieve_label_list = []
        
        # [新增 4] 初始化列表
        retrieved_relation_code_list = []

        for i in tqdm(range(len(df)), desc=f"Stack {path}"):
            id_list = df['retrieved_item_id'][i]

            cls_list = []
            mean_list = []
            text_list = []
            label_list = []
            
            # [新增 5] 子列表
            relation_list = []

            for item_id in id_list:
                index = id2index[item_id]  # O(1) 查找
                cls_list.append(df_database['cls_vec'][index])
                mean_list.append(df_database['mean_pooling_vec'][index])
                text_list.append(df_database['merged_text_vec'][index])
                label_list.append(df_database['label'][index])
                
                # [新增 6] 获取 relation_code
                relation_list.append(df_database['relation_code'][index])

            retrieved_visual_feature_embedding_cls_list.append(cls_list)
            retrieved_visual_feature_embedding_mean_list.append(mean_list)
            retrieved_textual_feature_embedding_list.append(text_list)
            retrieve_label_list.append(label_list)
            
            # [新增 7] 添加到大列表
            retrieved_relation_code_list.append(relation_list)

        df['retrieved_visual_feature_embedding_cls'] = retrieved_visual_feature_embedding_cls_list
        df['retrieved_visual_feature_embedding_mean'] = retrieved_visual_feature_embedding_mean_list
        df['retrieved_textual_feature_embedding'] = retrieved_textual_feature_embedding_list
        df['retrieved_label_list'] = retrieve_label_list
        
        # [新增 8] 保存最终结果
        df['retrieved_relation_code_list'] = retrieved_relation_code_list
        
        df.to_pickle(path)

    process(df_train, train_path)
    process(df_test, test_path)
    process(df_valid, valid_path)


if __name__ == "__main__":

    dataset_path = r'datasets/SMTPD/dataset.pkl'
    train_path = r'datasets/SMTPD/train222.pkl'
    valid_path = r'datasets/SMTPD/valid222.pkl'
    test_path = r'datasets/SMTPD/test222.pkl'
    retrieval_pool_path = r'datasets/SMTPD/retrieval_pool.pkl'

    split_and_save_pkl(dataset_path, train_path, valid_path, test_path)#分割数据集训练，验证，测试8：1：1
    print('Split dataset done!')

    create_retrieval_pool(train_path, valid_path, retrieval_pool_path)#合并训练集和验证集为检索池，垂直拼接
    print('Create retrieval pool done!')

    retrieval_data(500, train_path, retrieval_pool_path)
    retrieval_data(500, valid_path, retrieval_pool_path)
    retrieval_data(500, test_path, retrieval_pool_path)

    print('Retrieval done!')

    stack_retrieved_feature(train_path, valid_path, test_path)

    print('Stack retrieved feature done!')