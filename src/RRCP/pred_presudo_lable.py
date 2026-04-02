import logging
import os
import sys
import argparse
from datetime import datetime
from tqdm import tqdm
import pandas as pd  

import torch
from torch.utils.data import DataLoader

from dataset_v2 import MyData, custom_collate_fn
from predict_model_zhishu_gaosi_v2_vit import RRCP_Model as my_model  
import numpy as np
import setproctitle
import torch.distributions as D
import math 
import pickle

BLUE = '\033[94m'
ENDC = '\033[0m'

def mixture_nll(pi_logits, lambda_, mu, sigma, y_true):
    B = y_true.shape[0]
    y = y_true.view(B, 1)

    # ----- 指数分布 -----
    exp_dist = D.Exponential(rate=lambda_.view(-1))
    log_prob_exp = exp_dist.log_prob(y.view(-1)).view(B, 1)

    # ----- 截断高斯 -----
    log_prob_norms = []
    K = mu.shape[1]

    for k in range(K):
        normal = D.Normal(loc=mu[:, k], scale=sigma[:, k])
        prob_long = 1 - normal.cdf(torch.zeros_like(mu[:, k]))
        logp = normal.log_prob(y.view(-1)) - torch.log(prob_long + 1e-6)
        log_prob_norms.append(logp.view(B, 1))

    log_prob_all = torch.cat([log_prob_exp] + log_prob_norms, dim=1)  # [B, K+1]

    log_mix = torch.log_softmax(pi_logits, dim=1)

    total_log_prob = torch.logsumexp(log_mix + log_prob_all, dim=1)
    nll_loss = -torch.mean(total_log_prob)

    # 混合熵 penalty
    mix_probs = torch.softmax(pi_logits, dim=1)
    entropy = torch.sum(mix_probs * torch.log(mix_probs + 1e-6), dim=1).mean()

    return nll_loss, entropy

def compute_pred(pi_logits, lambda_, mu, sigma):
    # softmax 得到混合权重
    pi = torch.softmax(pi_logits, dim=1)   # [B, K+1]

    B, K = mu.shape

    # 1) 指数分布期望
    exp_mean = 1.0 / (lambda_.view(-1, 1) + 1e-6)   # [B, 1]

    # 2) 截断高斯期望
    eps = 1e-8
    alpha = -mu / (sigma + eps)                      # [B, K]
    phi = torch.exp(-0.5 * alpha**2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + torch.erf(alpha / math.sqrt(2)))

    trunc_norm_mean = mu + sigma * (phi / (1 - Phi + eps))   # [B, K]

    # 拼接成 K+1 个期望
    comp_means = torch.cat([exp_mean, trunc_norm_mean], dim=1)  # [B, K+1]

    # 混合预测值 = Σ pi * mean_k
    pred_value = torch.sum(pi * comp_means, dim=1, keepdim=True)  # [B,1]

    return pred_value

def compute_variance_and_confidence(pi_logits, lambda_, mu, sigma, eps=1e-8):
    """
    计算混合分布的总方差，并转换为置信度。
    Args:
        pi_logits: [B, K+1] 混合权重 logits
        lambda_: [B, 1] 指数分布 rate
        mu: [B, K] 截断高斯均值
        sigma: [B, K] 截断高斯标准差
    Returns:
        total_var: [B] 总方差
        confidence: [B] 置信度 (exp(-total_var))
    """
    pi = torch.softmax(pi_logits, dim=1)                # [B, K+1]
    B, K = mu.shape
    eps = 1e-8

    # 指数分量
    exp_mean = 1.0 / (lambda_ + eps)                    # [B, 1]
    exp_var  = 1.0 / (lambda_**2 + eps)                 # [B, 1]

    # 截断高斯（使用原始高斯方差近似，忽略截断影响）
    gauss_mean = mu                                      # [B, K]
    gauss_var  = sigma**2                                # [B, K]

    # 拼接所有分量的期望和方差
    comp_means = torch.cat([exp_mean, gauss_mean], dim=1)  # [B, K+1]
    comp_vars  = torch.cat([exp_var,  gauss_var],  dim=1)  # [B, K+1]

    # 混合期望
    mix_mean = torch.sum(pi * comp_means, dim=1, keepdim=True)  # [B,1]

    # 组内方差期望 E[Var]
    var_within = torch.sum(pi * comp_vars, dim=1)              # [B]
    # 组间方差 Var(E)
    var_between = torch.sum(pi * (comp_means - mix_mean)**2, dim=1)  # [B]
    total_var = var_within + var_between                        # [B]

    # 置信度：方差越小，置信度越高；使用指数负映射
    confidence = torch.exp(-total_var)                          # [B]

    return total_var, confidence


def seed_init(seed):
    seed = int(seed)
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def setup_logger():
    """简单设置日志"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger


def compute_variance_and_confidence(pi_logits, lambda_, mu, sigma, eps=1e-8):
    """
    计算混合分布的总方差，并转换为置信度。
    Args:
        pi_logits: [B, K+1] 混合权重 logits
        lambda_: [B, 1] 指数分布 rate
        mu: [B, K] 截断高斯均值
        sigma: [B, K] 截断高斯标准差
    Returns:
        total_var: [B] 总方差
        confidence: [B] 置信度 (exp(-total_var))
    """
    pi = torch.softmax(pi_logits, dim=1)                # [B, K+1]
    B, K = mu.shape
    eps = 1e-8

    # 指数分量
    exp_mean = 1.0 / (lambda_ + eps)                    # [B, 1]
    exp_var  = 1.0 / (lambda_**2 + eps)                 # [B, 1]

    # 截断高斯（使用原始高斯方差近似，忽略截断影响）
    gauss_mean = mu                                      # [B, K]
    gauss_var  = sigma**2                                # [B, K]

    # 拼接所有分量的期望和方差
    comp_means = torch.cat([exp_mean, gauss_mean], dim=1)  # [B, K+1]
    comp_vars  = torch.cat([exp_var,  gauss_var],  dim=1)  # [B, K+1]

    # 混合期望
    mix_mean = torch.sum(pi * comp_means, dim=1, keepdim=True)  # [B,1]

    # 组内方差期望 E[Var]
    var_within = torch.sum(pi * comp_vars, dim=1)              # [B]
    # 组间方差 Var(E)
    var_between = torch.sum(pi * (comp_means - mix_mean)**2, dim=1)  # [B]
    total_var = var_within + var_between                        # [B]

    # 置信度：方差越小，置信度越高；使用指数负映射
    confidence = torch.exp(-total_var)                          # [B]

    return total_var, confidence

def generate_pseudo_labels_for_dataset(args, model, dataset_type, device, logger):
    """为指定类型的数据集生成伪标签（保证顺序和原始数据集一致）"""
    model.eval()
    
    # 数据集文件路径
    data_path = os.path.join(args.dataset_path, args.dataset_id, f'{dataset_type}222.pkl')
    if not os.path.exists(data_path):
        logger.warning(f"数据集文件 {data_path} 不存在，跳过伪标签生成")
        return None
    
    # 加载原始数据（仅用于验证，不再直接取image_id）
    try:
        original_data = pd.read_pickle(data_path)  # 核心修改2：用pd.read_pickle更兼容DataFrame
    except Exception as e:
        with open(data_path, 'rb') as f:
            original_data = pickle.load(f)
    # 确保原始数据是DataFrame，统一格式
    if not isinstance(original_data, pd.DataFrame):
        original_data = pd.DataFrame(original_data)
    
    # 核心修改3：增加image_id列检查，避免报错
    if 'image_id' not in original_data.columns:
        logger.error(f"原始数据集 {data_path} 缺失image_id列！")
        return None
    original_data['image_id'] = original_data['image_id'].astype(str).str.strip()
    original_ids = original_data['image_id'].tolist()  # 原始顺序的image_id
    
    # 创建数据集和数据加载器（关键修复：关闭多线程，确保顺序）
    dataset = MyData(args.retrieval_num, data_path)
    # 核心修改1：num_workers=0，关闭多线程，避免顺序打乱；shuffle=False强制顺序
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=custom_collate_fn,
        shuffle=False,  # 严格保持原始顺序
        num_workers=0,  # 关闭多线程，避免顺序错位
        pin_memory=True,
        drop_last=False  # 保留最后一个批次，避免样本丢失
    )
    
    
    all_preds = []
    all_confs = []          # 新增：收集置信度
    all_image_ids = []
    
    logger.info(f"开始为{dataset_type}集生成伪标签（保证顺序一致）...")
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f'生成{dataset_type}集伪标签'):
            # 提取 image_id 和模型输入（与原来相同）
            try:
                batch_image_ids = batch[-1]
                batch_image_ids = [str(id).strip() for id in batch_image_ids]
            except Exception as e:
                logger.error(f"从batch中获取image_id失败：{str(e)}")
                return None
            
            model_inputs = batch[:-1]
            model_inputs = [
                item.to(device) if isinstance(item, torch.Tensor) else item
                for item in model_inputs
            ]
            
            mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
            retrieved_textual_feature_embedding, retrieved_label_list, label = model_inputs

            # 模型前向推理
            pi_logits, lambda_, mu, sigma, _ = model.forward(
                mean_pooling_vec, merge_text_vec,
                retrieved_visual_feature_embedding_cls,
                retrieved_textual_feature_embedding,
                retrieved_label_list
            )

            # 计算预测值
            pred_value = compute_pred(pi_logits, lambda_, mu, sigma)
            
            # 计算方差和置信度
            total_var, confidence = compute_variance_and_confidence(pi_logits, lambda_, mu, sigma)
            
            # 收集结果（移到CPU并转为numpy）
            all_preds.extend(pred_value.cpu().numpy().reshape(-1))
            all_confs.extend(confidence.cpu().numpy().reshape(-1))
            all_image_ids.extend(batch_image_ids)
    
    # 后续顺序验证和对齐逻辑（与原来相同，但需同时处理置信度）
    logger.info(f"验证{dataset_type}集顺序...")
    if len(all_image_ids) != len(original_ids):
        logger.warning(f"{dataset_type}集：预测样本数({len(all_image_ids)}) ≠ 原始样本数({len(original_ids)})")
        min_len = min(len(all_image_ids), len(original_ids))
        all_image_ids = all_image_ids[:min_len]
        all_preds = all_preds[:min_len]
        all_confs = all_confs[:min_len]
    
    # 检查顺序并强制对齐（同时处理pred和conf）
    check_len = min(10, len(all_image_ids), len(original_ids))
    if all_image_ids[:check_len] == original_ids[:check_len]:
        logger.info(f"✅ {dataset_type}集前{check_len}个image_id顺序和原始一致！")
    else:
        logger.warning(f"❌ {dataset_type}集前{check_len}个image_id顺序不一致！")
        logger.info("🔧 强制按原始顺序重新对齐伪标签和置信度...")
        pred_map = dict(zip(all_image_ids, all_preds))
        conf_map = dict(zip(all_image_ids, all_confs))
        aligned_preds = [pred_map.get(id, np.nan) for id in original_ids]
        aligned_confs = [conf_map.get(id, np.nan) for id in original_ids]
        all_image_ids = original_ids
        all_preds = aligned_preds
        all_confs = aligned_confs
    
    # 创建包含置信度的DataFrame
    pseudo_data = pd.DataFrame({
        'image_id': all_image_ids,
        'pseudo_label': np.array(all_preds, dtype=np.float32),
        'confidence': np.array(all_confs, dtype=np.float32)
    })
    
    # 最终按原始顺序排序（兜底）
    pseudo_data['_original_idx'] = pseudo_data['image_id'].map(
        {id: idx for idx, id in enumerate(original_ids)}
    )
    pseudo_data = pseudo_data.sort_values(by='_original_idx', na_position='last')\
                            .drop(columns=['_original_idx'])\
                            .reset_index(drop=True)
    
    # 保存伪标签数据（现在包含置信度）
    pseudo_save_path = os.path.join(args.dataset_path, args.dataset_id, f'{dataset_type}_pseudo_labels.pkl')
    pseudo_data.to_pickle(pseudo_save_path)
    
    # 打印统计信息
    valid_preds = [p for p in all_preds if not np.isnan(p)]
    valid_confs = [c for c in all_confs if not np.isnan(c)]
    logger.info(f"{dataset_type}集伪标签已保存至: {pseudo_save_path}")
    logger.info(f"伪标签统计 - 有效数量: {len(valid_preds)}, 最小值: {np.min(valid_preds):.4f}, 最大值: {np.max(valid_preds):.4f}, 平均值: {np.mean(valid_preds):.4f}")
    logger.info(f"置信度统计 - 有效数量: {len(valid_confs)}, 最小值: {np.min(valid_confs):.4f}, 最大值: {np.max(valid_confs):.4f}, 平均值: {np.mean(valid_confs):.4f}")
    
    return pseudo_save_path
def main():
    parser = argparse.ArgumentParser()

    # 基础配置
    parser.add_argument('--seed', default='2024', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--batch_size', default=64, type=int)

    # 数据集配置
    parser.add_argument('--dataset_id', default='ICIP', type=str)
    parser.add_argument('--dataset_path', default=r'./datasets', type=str)
    parser.add_argument('--retrieval_num', default=500, type=int)

    # 模型配置
    parser.add_argument('--model_weight_path', required=True, type=str, 
                        help='saved_models/train_skapp_all_items_INS_500_MAE_2026-02-12_11-27-36/trained_model/model_7.pth')
    parser.add_argument('--model_id', default='skapp_all_items', type=str)

    args = parser.parse_args()

    # 初始化
    seed_init(args.seed)
    logger = setup_logger()
    device = torch.device(args.device)

    # 打印基础信息
    logger.info(BLUE + "="*60 + ENDC)
    logger.info(BLUE + "直接加载模型生成伪标签（train/valid/test）" + ENDC)
    logger.info(BLUE + "="*60 + ENDC)
    logger.info(f"模型权重路径: {args.model_weight_path}")
    logger.info(f"数据集路径: {args.dataset_path}/{args.dataset_id}")
    logger.info(f"设备: {args.device}")

    # 检查模型权重
    if not os.path.exists(args.model_weight_path):
        logger.error(f"模型权重文件不存在: {args.model_weight_path}")
        sys.exit(1)

    # 加载模型
    logger.info("加载模型...")
    try:
        model = my_model(retrieval_num=args.retrieval_num).to(device)
        # 核心修改8：加载模型时忽略无关键（如果有）
        state_dict = torch.load(args.model_weight_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)  # strict=False避免权重不匹配报错
        logger.info("模型加载成功！")
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        sys.exit(1)

    # 生成 train/valid/test 三个数据集的伪标签
    dataset_types = ['train', 'valid', 'test']
    for dtype in dataset_types:
        generate_pseudo_labels_for_dataset(args, model, dtype, device, logger)

    # 完成提示
    logger.info(BLUE + "="*60 + ENDC)
    logger.info("伪标签生成完成！")
    logger.info(f"生成的文件保存在: {args.dataset_path}/{args.dataset_id}/")
    logger.info("文件列表：train_pseudo_labels.pkl、valid_pseudo_labels.pkl、test_pseudo_labels.pkl")

if __name__ == '__main__':
    setproctitle.setproctitle('Generate_Pseudo_Labels_ICIP')  # 可选：设置进程名
    main()