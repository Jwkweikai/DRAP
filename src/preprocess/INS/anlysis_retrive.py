import pandas as pd
import numpy as np
from tqdm import tqdm
import os

def compare_retrieval_strategy_v3(data_path, retrieval_pool_path, sample_size=1000, candidate_multiplier=20, time_scale='day'):
    """
    深度分析脚本 v3：对比时间分桶(Day/Hour)与评论数(comment_num)对检索的影响
    """
    print(f"正在加载数据进行多维度对比分析...")
    if not os.path.exists(data_path) or not os.path.exists(retrieval_pool_path):
        print("错误：未找到指定的 .pkl 文件，请检查路径。")
        return

    dataset = pd.read_pickle(retrieval_pool_path)
    data = pd.read_pickle(data_path)
    
    if len(data) > sample_size:
        data = data.sample(sample_size, random_state=42).reset_index(drop=True)

    # --- 时间分桶处理 ---
    if time_scale == 'day':
        bucket_size = 86400
    elif time_scale == 'hour':
        bucket_size = 3600
    else:
        bucket_size = 1

    # 预计算池子和查询的时间桶
    pool_time_bucket = (dataset['taken_timestamp'].values // bucket_size).astype(int)
    query_time_bucket = (data['taken_timestamp'].values // bucket_size).astype(int)
    
    # 提取其它特征
    pool_user = dataset['user_id'].values
    pool_comm = dataset['comment_num'].values
    pool_pseudo = dataset['pseudo_label'].values.astype(np.float32)
    pool_ids = dataset['image_id'].values

    query_user = data['user_id'].values
    query_comm = data['comment_num'].values
    query_pseudo = data['pseudo_label'].values.astype(np.float32)
    query_ids = data['image_id'].values

    candidate_num = 500 * candidate_multiplier # 默认 10,000
    top_k = 500

    results = {
        'old_hits_sec': [],  # 原始秒级匹配数
        'new_hits_bucket': [], # 新的天级/小时级匹配数
        'with_comm_hits': [], # 加上评论数后的匹配数
        'overlap_no_vs_yes_comm': [] # Top-500 结果交集
    }

    print(f"开始模拟双阶段检索 (时间尺度: {time_scale})...")
    
    for i in tqdm(range(len(data)), desc="Analyzing Strategies"):
        # --- Stage 1: 粗排 (圈定 10,000 个伪标签相近的候选) ---
        dist = np.abs(pool_pseudo - query_pseudo[i])
        dist[pool_ids == query_ids[i]] = np.inf
        idx = np.argpartition(dist, candidate_num)[:candidate_num]
        
        # --- 维度 1: 原始秒级匹配 (User + Exact Time) ---
        m_sec = (pool_user[idx] == query_user[i]).astype(int) + \
                (dataset['taken_timestamp'].values[idx] == data['taken_timestamp'].values[i]).astype(int)
        
        # --- 维度 2: 改进级匹配 (User + Time Bucket) ---
        m_bucket = (pool_user[idx] == query_user[i]).astype(int) + \
                   (pool_time_bucket[idx] == query_time_bucket[i]).astype(int)
        
        # --- 维度 3: 加上评论数匹配 ---
        m_comm = m_bucket + (pool_comm[idx] == query_comm[i]).astype(int)

        # 模拟最终排序过程获取 ID
        # 策略 A: 仅 User + Time Bucket
        score_a = m_bucket + (1.0 / (dist[idx] + 1.0)) * 1e-6
        rank_a = idx[np.argsort(score_a)[::-1][:top_k]]
        
        # 策略 B: User + Time Bucket + Comm
        score_b = m_comm + (1.0 / (dist[idx] + 1.0)) * 1e-6
        rank_b = idx[np.argsort(score_b)[::-1][:top_k]]

        # 记录统计值
        results['old_hits_sec'].append(np.sum(m_sec > 0))
        results['new_hits_bucket'].append(np.sum(m_bucket > 0))
        results['with_comm_hits'].append(np.sum(m_comm > 0))
        results['overlap_no_vs_yes_comm'].append(len(set(rank_a) & set(rank_b)))

    # --- 输出对比报告 ---
    print("\n" + "="*55)
    print(f"    检索策略改进对比报告 (时间粒度: {time_scale})")
    print("="*55)
    
    avg_sec = np.mean(results['old_hits_sec'])
    avg_bucket = np.mean(results['new_hits_bucket'])
    avg_comm = np.mean(results['with_comm_hits'])
    avg_overlap = np.mean(results['overlap_no_vs_yes_comm'])
    
    print(f"1. 特征命中率对比 (在 10,000 个候选邻居中)：")
    print(f"   - [原始] 秒级精确匹配: {avg_sec:.2f} 个")
    print(f"   - [改进] {time_scale}级分桶匹配: {avg_bucket:.2f} 个")
    print(f"   - [增益] 提升比例: {((avg_bucket-avg_sec)/avg_sec)*100:.1f}%")
    
    print("-" * 55)
    print(f"2. 评论数 (comment_num) 的影响：")
    print(f"   - 加上评论数后的总命中: {avg_comm:.2f} 个")
    print(f"   - 评论数独立贡献匹配: {avg_comm - avg_bucket:.2f} 个")
    print(f"   - Top-500 结果一致性: {avg_overlap:.1f} / 500 (交集)")

    print("-" * 55)
    print("【深度分析与论文建议】：")
    
    if avg_bucket > avg_sec * 2:
        print(f"结论：放宽时间维度后，检索到的‘有意义邻居’数量翻了 {avg_bucket/avg_sec:.1f} 倍。")
        print(f"这意味着模型现在能学到同一天内更稳健的发布模式，而不只是靠撞运气。")
    
    if avg_comm - avg_bucket < 5:
        print("结论：评论数在该数据集下几乎无法提供匹配。建议将其从特征码中移除以减少噪声。")
    elif avg_comm - avg_bucket > 100:
        print("警告：评论数匹配过多，需检查是否因大量 0 评论导致了误匹配。")

    print("="*55)

if __name__ == "__main__":
    # 建议使用 v14 或你最新的 pkl 文件进行测试
    retrieval_pool_p = 'datasets/INS/retrieval_pool_v14.pkl'
    test_p = 'datasets/INS/test_v14.pkl' 
    
    # 也可以尝试把 time_scale 改成 'hour' 看看细微区别
    compare_retrieval_strategy_v3(test_p, retrieval_pool_p, time_scale='day')