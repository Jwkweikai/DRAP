import logging
import os
import sys
import argparse
from datetime import datetime
from tqdm import tqdm

import torch
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader

from dataset import MyData, custom_collate_fn
# 暂时v2
from predict_model_zhishu_gaosi_v2_vit import RRCP_Model as my_model  
import random
import numpy as np
from scipy.stats import spearmanr
import setproctitle
import torch.distributions as D
import math 
import torch.nn.functional as F
import pickle

BLUE = '\033[94m'
ENDC = '\033[0m'

# ... (mixture_nll, compute_pred, seed_init, print_init_msg 等辅助函数保持不变) ...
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

def seed_init(seed):
    seed = int(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def print_init_msg(logger, args):
    logger.info(BLUE + 'Random Seed: ' + ENDC + f"{args.seed} ")
    logger.info(BLUE + 'Device: ' + ENDC + f"{args.device} ")
    logger.info(BLUE + 'Model: ' + ENDC + f"{args.model_id} ")
    logger.info(BLUE + "Dataset: " + ENDC + f"{args.dataset_id}")
    logger.info(BLUE + "Metric: " + ENDC + f"{args.metric}")
    logger.info(BLUE + "Optimizer: " + ENDC + f"{args.optim}(lr = {args.lr})")
    logger.info(BLUE + "Total Epoch: " + ENDC + f"{args.epochs} Turns")
    logger.info(BLUE + "Retrieval Num: " + ENDC + f"{args.retrieval_num}")
    logger.info(BLUE + "Early Stop: " + ENDC + f"{args.early_stop_turns} Turns")
    logger.info(BLUE + "Batch Size: " + ENDC + f"{args.batch_size}")
    logger.info(BLUE + "Training Starts!" + ENDC)

def make_saving_folder_and_logger(args):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder_name = f"train_{args.model_id}_{args.dataset_id}_{args.retrieval_num}_{args.metric}_{timestamp}"
    father_folder_name = args.save
    if not os.path.exists(father_folder_name):
        os.makedirs(father_folder_name)
    folder_path = os.path.join(father_folder_name, folder_name)
    os.mkdir(folder_path)
    os.mkdir(os.path.join(folder_path, "trained_model"))
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    file_handler = logging.FileHandler(f'{father_folder_name}/{folder_name}/log.txt')
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return father_folder_name, folder_name, logger

def delete_model(father_folder_name, folder_name, min_turn):
    model_name_list = os.listdir(f"{father_folder_name}/{folder_name}/trained_model")
    for i in range(len(model_name_list)):
        if model_name_list[i] != f'model_{min_turn}.pth' and model_name_list[i] != 'best.pth': # 保护 best.pth 不被删
            os.remove(os.path.join(f'{father_folder_name}/{folder_name}/trained_model', model_name_list[i]))

def force_stop(msg):
    print(msg)
    sys.exit(1)


# --------------------------------------------------------
# 测试函数（输出 MSE, MAE, SRC, MSLE）
# --------------------------------------------------------
def run_test(args, model, test_data_loader, device):
    model.eval()

    mse_list = []
    mae_list = []
    all_pred = []
    all_label = []

    with torch.no_grad():
        for batch in tqdm(test_data_loader, desc="Testing Progress"):
            batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]

            mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
            retrieved_textual_feature_embedding, retrieved_label_list, label = batch

            pi_logits, lambda_, mu, sigma,_ = model.forward(mean_pooling_vec, merge_text_vec,
                                                                   retrieved_visual_feature_embedding_cls,
                                                                   retrieved_textual_feature_embedding,
                                                                   retrieved_label_list)

            target = label.type(torch.float32)
            pred_value = compute_pred(pi_logits, lambda_, mu, sigma)

            # 1. MSE & MAE (Batch level average)
            mse = torch.mean((pred_value - target) ** 2).item()
            mae = torch.mean(torch.abs(pred_value - target)).item() 

            mse_list.append(mse)
            mae_list.append(mae)

            all_pred.extend(pred_value.cpu().numpy().reshape(-1))
            all_label.extend(target.cpu().numpy().reshape(-1))

    # 转换 list 为 numpy array 以便整体计算
    all_pred = np.array(all_pred)
    all_label = np.array(all_label)

    # 2. Spearman Correlation
    try:
        src, _ = spearmanr(all_pred, all_label)
    except:
        src = 0

    # 3. [新增] MSLE Calculation
    # 安全处理：MSLE 要求输入非负。我们用 np.maximum(0, x) 截断一下，防止 log 报错。
    # 公式: mean( (log(pred+1) - log(true+1))^2 )
    pred_safe = np.maximum(all_pred, 0)
    label_safe = np.maximum(all_label, 0)
    msle = np.mean((np.log1p(pred_safe) - np.log1p(label_safe)) ** 2)

    return np.mean(mse_list), np.mean(mae_list), src, msle, all_pred, all_label

# --------------------------------------------------------
# 新增：生成伪标签函数
# --------------------------------------------------------
def generate_pseudo_labels_for_dataset(args, model, dataset_type, device, logger):
    """为指定类型的数据集生成伪标签"""
    model.eval()
    
    # 数据集文件路径
    data_path = os.path.join(args.dataset_path, args.dataset_id, f'{dataset_type}222.pkl')
    if not os.path.exists(data_path):
        logger.warning(f"数据集文件 {data_path} 不存在，跳过伪标签生成")
        return None
    
    # 加载原始数据
    with open(data_path, 'rb') as f:
        original_data = pickle.load(f)
    
    # 创建数据集和数据加载器
    dataset = MyData(args.retrieval_num, data_path)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=custom_collate_fn,
        shuffle=False,  # 保持顺序一致
        num_workers=2,
        pin_memory=True
    )
    
    all_preds = []
    all_image_ids = []
    
    logger.info(f"开始为{dataset_type}集生成伪标签...")
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f'生成{dataset_type}集伪标签'):
            batch = [item.to(device) if isinstance(item, torch.Tensor) else item for item in batch]

            mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
            retrieved_textual_feature_embedding, retrieved_label_list, label = batch

            pi_logits, lambda_, mu, sigma, _ = model.forward(
                mean_pooling_vec, merge_text_vec,
                retrieved_visual_feature_embedding_cls,
                retrieved_textual_feature_embedding,
                retrieved_label_list
            )

            pred_value = compute_pred(pi_logits, lambda_, mu, sigma)
            all_preds.extend(pred_value.cpu().numpy().reshape(-1))
    
    # 假设原始数据中有image_id信息
    # 这里需要根据你的实际数据结构来获取image_id
    # 假设数据结构是一个字典，其中包含'image_id'键
    if 'image_id' in original_data:
        all_image_ids = original_data['image_id']
    else:
        # 如果没有image_id，使用索引作为image_id
        all_image_ids = list(range(len(all_preds)))
    
    # 创建伪标签数据结构：包含两列，image_id和pseudo_label
    pseudo_data = {
        'image_id': all_image_ids,
        'pseudo_label': np.array(all_preds, dtype=np.float32)
    }
    
    # 保存伪标签数据
    pseudo_save_path = os.path.join(args.dataset_path, args.dataset_id, f'{dataset_type}_pseudo_labels.pkl')
    with open(pseudo_save_path, 'wb') as f:
        pickle.dump(pseudo_data, f)
    
    logger.info(f"{dataset_type}集伪标签已保存至: {pseudo_save_path}")
    logger.info(f"伪标签统计 - 数量: {len(all_preds)}, 最小值: {np.min(all_preds):.4f}, 最大值: {np.max(all_preds):.4f}, 平均值: {np.mean(all_preds):.4f}")
    
    return pseudo_save_path

# --------------------------------------------------------
# 训练代码
# --------------------------------------------------------
def train_val(args):

    father_folder_name, folder_name, logger = make_saving_folder_and_logger(args)
    device = torch.device(args.device)

    # 加载 train / valid / test
    train_data = MyData(args.retrieval_num, os.path.join(args.dataset_path, args.dataset_id, 'train222.pkl'))
    valid_data = MyData(args.retrieval_num, os.path.join(args.dataset_path, args.dataset_id, 'valid222.pkl'))
    test_data = MyData(args.retrieval_num, os.path.join(args.dataset_path, args.dataset_id, 'test222.pkl'))
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        collate_fn=custom_collate_fn,
        shuffle=True,              
        num_workers=4,            
        pin_memory=True,           
        persistent_workers=True    
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=args.batch_size,
        collate_fn=custom_collate_fn,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        collate_fn=custom_collate_fn,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )
    # train_loader = DataLoader(
    #     train_data,
    #     batch_size=args.batch_size,
    #     collate_fn=custom_collate_fn,
    #     shuffle=True,              
    #     num_workers=1,            
    #     pin_memory=False,           
    #     persistent_workers=True    
    # )

    # valid_loader = DataLoader(
    #     valid_data,
    #     batch_size=args.batch_size,
    #     collate_fn=custom_collate_fn,
    #     shuffle=False,
    #     num_workers=1,
    #     pin_memory=False,
    #     persistent_workers=True
    # )

    # test_loader = DataLoader(
    #     test_data,
    #     batch_size=args.batch_size,
    #     collate_fn=custom_collate_fn,
    #     shuffle=False,
    #     num_workers=1,
    #     pin_memory=False,
    #     persistent_workers=True
    # )
    
    model = my_model(retrieval_num=args.retrieval_num).to(device)

    # Loss
    if args.loss == 'BCE':
        loss_fn = torch.nn.BCELoss()
    elif args.loss == 'MSE':
        loss_fn = torch.nn.MSELoss()
    else:
        force_stop('Invalid parameter loss!')
    loss_fn.to(device)

    # Optim
    if args.optim == 'Adam':
        optim = Adam(model.parameters(), args.lr)
    elif args.optim == 'SGD':
        optim = SGD(model.parameters(), args.lr)
    else:
        force_stop('Invalid parameter optim!')

    best_valid_mae = float('inf') 
    best_epoch = 0
    patience = 0
    print_init_msg(logger, args)
    
    for epoch in range(args.epochs):
        logger.info(f"========== Epoch {epoch+1} ==========")

        train_loss, valid_mae = run_one_epoch(
            args, model, loss_fn, optim,
            train_loader, valid_loader, device, epoch
        )

        logger.info(f"Train Loss = {train_loss:.6f}")
        logger.info(f"Valid MAE  = {valid_mae:.6f}")

        # -------- Test（增加 MSLE 打印）--------
        # [修改] 接收 6 个返回值
        test_mse, test_mae, test_src, test_msle, _, _ = run_test(args, model, test_loader, device)
        
        logger.info(f"Test  MSE  = {test_mse:.6f}")
        logger.info(f"Test  MAE  = {test_mae:.6f}")
        logger.info(f"Test  MSLE = {test_msle:.6f}") # [新增]
        logger.info(f"Test  SRC  = {test_src:.6f}")

        # -------- Early Stopping（基于 MAE）--------
        if valid_mae < best_valid_mae:
            best_valid_mae = valid_mae
            best_epoch = epoch + 1
            patience = 0

            torch.save(
                model.state_dict(),
                f"{father_folder_name}/{folder_name}/trained_model/best.pth"
            )
            # 同时也保存一个带 epoch 的版本，方便回溯
            torch.save(
                model.state_dict(),
                f"{father_folder_name}/{folder_name}/trained_model/model_{best_epoch}.pth"
            )
            # [修改] 高光时刻记录 MSLE
            logger.critical(f"🔥 New Best Epoch {best_epoch} | MAE: {valid_mae:.4f} | MSLE: {test_msle:.4f}")

        else:
            patience += 1

        if patience >= args.early_stop_turns:
            logger.warning("Early stopping triggered.")
            break

    # 清理非最佳模型，但保留 best epoch
    delete_model(father_folder_name, folder_name, best_epoch)

    logger.info(BLUE + "Training Ended!" + ENDC)
    logger.info(f"Loading Best Model from Epoch {best_epoch} ...")

    # ----------------------------------------------------
    # 加载最佳模型
    # ----------------------------------------------------
    best_model_path = f"{father_folder_name}/{folder_name}/trained_model/best.pth"
    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )
    model.eval()

    # [修改] 最终结果也加上 MSLE
    final_mse, final_mae, final_src, final_msle, final_preds, final_labels = run_test(args, model, test_loader, device)

    logger.critical("======== FINAL RESULT ========")
    logger.critical(f"BEST Epoch = {best_epoch}")
    logger.critical(f"MSE  = {final_mse:.6f}")
    logger.critical(f"MAE  = {final_mae:.6f}")
    logger.critical(f"MSLE = {final_msle:.6f}") # [新增]
    logger.critical(f"SRC  = {final_src:.6f}")
    logger.critical("==============================")
    
    # ----------------------------------------------------
    # [新增] 训练完成后，为所有数据集生成伪标签
    # ----------------------------------------------------
    logger.info("\n" + "="*60)
    logger.info("开始为所有数据集生成伪标签...")
    
    # 为训练集生成伪标签
    train_pseudo_path = generate_pseudo_labels_for_dataset(args, model, "train", device, logger)
    
    # 为验证集生成伪标签
    valid_pseudo_path = generate_pseudo_labels_for_dataset(args, model, "valid", device, logger)
    
    # 为测试集生成伪标签
    test_pseudo_path = generate_pseudo_labels_for_dataset(args, model, "test", device, logger)
    
    # 保存伪标签的元信息
    pseudo_meta_info = {
        'timestamp': datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        'model_id': args.model_id,
        'dataset_id': args.dataset_id,
        'retrieval_num': args.retrieval_num,
        'best_epoch': best_epoch,
        'final_metrics': {
            'MSE': final_mse,
            'MAE': final_mae,
            'MSLE': final_msle,
            'SRC': final_src
        },
        'pseudo_label_paths': {
            'train': train_pseudo_path,
            'valid': valid_pseudo_path,
            'test': test_pseudo_path
        },
        'best_model_path': best_model_path,
        'training_folder': os.path.join(father_folder_name, folder_name)
    }
    
    meta_path = os.path.join(father_folder_name, folder_name, "pseudo_labels_meta.pkl")
    with open(meta_path, 'wb') as f:
        pickle.dump(pseudo_meta_info, f)
    
    logger.info(f"伪标签元信息已保存至: {meta_path}")
    
    # 同时保存一个文本格式的伪标签文件，方便查看
    txt_path = os.path.join(father_folder_name, folder_name, "pseudo_labels_summary.txt")
    with open(txt_path, 'w') as f:
        f.write("伪标签生成总结\n")
        f.write("="*50 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"模型: {args.model_id}\n")
        f.write(f"数据集: {args.dataset_id}\n")
        f.write(f"最佳轮次: {best_epoch}\n")
        f.write(f"最终测试集MAE: {final_mae:.6f}\n")
        f.write(f"最终测试集MSE: {final_mse:.6f}\n")
        f.write("\n伪标签文件:\n")
        f.write(f"  训练集: {train_pseudo_path}\n")
        f.write(f"  验证集: {valid_pseudo_path}\n")
        f.write(f"  测试集: {test_pseudo_path}\n")
        f.write(f"  元信息: {meta_path}\n")
    
    logger.info(f"伪标签总结已保存至: {txt_path}")
    logger.info("="*60)
    logger.info("伪标签生成完成！")
    logger.info("生成的伪标签可用于后续检索任务。")
    logger.info("="*60)


# --------------------------------------------------------
# run_one_epoch (保持不变)
# --------------------------------------------------------
def run_one_epoch(args, model, loss_fn, optim,
                  train_loader, valid_loader, device, epoch):

    # =======================
    # Train
    # =======================
    model.train()
    total_train_loss = 0.0
    total_train_cnt = 0

    # VIB KL Annealing (预热) 策略
    if epoch < 50:
        beta = 0.0005

    for batch in tqdm(train_loader, desc='Training Progress'):
        batch = [x.to(device) if isinstance(x, torch.Tensor) else x for x in batch]

        mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
        retrieved_textual_feature_embedding, retrieved_label_list, \
        label = batch

        pi_logits, lambda_, mu, sigma, con_loss = model(
            mean_pooling_vec, merge_text_vec,
            retrieved_visual_feature_embedding_cls,
            retrieved_textual_feature_embedding,
            retrieved_label_list
        )

        target = label.float()
        pred_value = compute_pred(pi_logits, lambda_, mu, sigma)

        mse_loss = loss_fn(pred_value, target)
        nll_loss, _ = mixture_nll(pi_logits, lambda_, mu, sigma, target)

        # 动态调整 VIB loss 权重 (这里假设你要跑的是 v2_vit 版本，没有返回辅助 loss，如果是新版请替换为之前给你的完整逻辑)
        loss = mse_loss + 0.1 * nll_loss + 0.5 * con_loss

        optim.zero_grad()
        loss.backward()
        optim.step()

        total_train_loss += loss.item() * target.size(0)
        total_train_cnt += target.size(0)

    train_loss = total_train_loss / total_train_cnt

    # =======================
    # Valid（计算 MAE）
    # =======================
    model.eval()
    total_ae = 0.0 
    total_cnt = 0

    with torch.no_grad():
        for batch in tqdm(valid_loader, desc='Validating Progress'):
            batch = [x.to(device) if isinstance(x, torch.Tensor) else x for x in batch]

            mean_pooling_vec, merge_text_vec, retrieved_visual_feature_embedding_cls, \
            retrieved_textual_feature_embedding, retrieved_label_list, \
            label = batch

            pi_logits, lambda_, mu, sigma, _ = model(
                mean_pooling_vec, merge_text_vec,
                retrieved_visual_feature_embedding_cls,
                retrieved_textual_feature_embedding,
                retrieved_label_list
            )

            target = label.float()
            pred_value = compute_pred(pi_logits, lambda_, mu, sigma)

            ae = torch.abs(pred_value - target)
            total_ae += ae.sum().item()
            total_cnt += target.numel()

    valid_mae = total_ae / total_cnt

    return train_loss, valid_mae


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', default='2024', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--metric', default='MAE', type=str) 
    parser.add_argument('--save', default=r'./saved_models/', type=str)
    parser.add_argument('--epochs', default=1000, type=int)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--early_stop_turns', default=10, type=int)
    parser.add_argument('--loss', default='MSE', type=str)
    parser.add_argument('--optim', default='Adam', type=str)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--decay_rate', default=1.0, type=float)

    parser.add_argument('--dataset_id', default='ICIP', type=str)
    parser.add_argument('--dataset_path', default=r'./datasets', type=str)

    parser.add_argument('--retrieval_num', default=500, type=int)
    parser.add_argument('--model_id', default='skapp_all_items', type=str)

    args = parser.parse_args()

    seed_init(args.seed)
    train_val(args)


if __name__ == '__main__':
    main()