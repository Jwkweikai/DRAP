

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ---------------- Contrastive Encoder ----------------
import torch
import torch.nn as nn
import torch.nn.functional as F



# ---------------- RRCP Model ----------------
class RRCP_Model(nn.Module):
    def __init__(self, retrieval_num, alpha=0.5, feature_dim=768):
        super().__init__()
        self.alpha = alpha
        self.feature_dim = feature_dim
        self.retrieval_num = retrieval_num

        self.predict_linear_1 = nn.Linear(feature_dim * 4, feature_dim)

        self.label_embedding_linear = nn.Linear(retrieval_num, feature_dim)

        # 替换为自定义带偏置的多头注意力
        self.multihead_attn_vis = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=8, batch_first=True)
        self.multihead_attn_text = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=8, batch_first=True)

        # 混合分布输出
        self.K = 1
        self.mixture_logits_layer = nn.Linear(feature_dim*2, self.K+1)
        self.gauss_mu = nn.Sequential(nn.Linear(feature_dim*2, self.K), nn.Softplus())
        self.gauss_sigma = nn.Sequential(nn.Linear(feature_dim*2, self.K), nn.Softplus())
        self.lambda_layer = nn.Sequential(nn.Linear(feature_dim*2, 1), nn.Softplus(beta=0.5))
        self.relu = nn.ReLU()

        self.signal = 1
        
        self.a = 0.5 
        self.b = 0.5


    def forward(self, mean_pooling_vec, merge_text_vec,
                    retrieved_visual_feature_embedding_cls,  # 修改点1：对应 batch 第 3 位
                    retrieved_textual_feature_embedding,     # 修改点2：对应 batch 第 4 位
                    retrieved_label_list):
        B = mean_pooling_vec.shape[0]
        # --- 1. 维度整理 (统一处理 squeeze 逻辑) ---
        if retrieved_textual_feature_embedding.dim() == 4:
            # 这里的顺序也要随着参数名对齐
            retrieved_textual_feature_embedding = retrieved_textual_feature_embedding.squeeze(2)
            retrieved_visual_feature_embedding_cls = retrieved_visual_feature_embedding_cls.squeeze(2)

        # 确保截断到检索数量
        retrieved_textual_feature_embedding = retrieved_textual_feature_embedding[:, :self.retrieval_num]
        retrieved_visual_feature_embedding_cls = retrieved_visual_feature_embedding_cls[:, :self.retrieval_num]
        retrieved_label_list = retrieved_label_list[:, :self.retrieval_num]



        # --- 5. 偏置矩阵构造 ---
        # packed_feature 是 [视觉, 文本] 拼接

        # --- 7. 主干 Attention ---
        output_vis, _ = self.multihead_attn_vis(mean_pooling_vec, retrieved_visual_feature_embedding_cls, retrieved_visual_feature_embedding_cls)
        output_text, _ = self.multihead_attn_text(merge_text_vec, retrieved_textual_feature_embedding, retrieved_textual_feature_embedding)
        
        output_vis = torch.cat([output_vis, mean_pooling_vec], dim=-1)
        output_text = torch.cat([output_text, merge_text_vec], dim=-1)
        output_flat_vis = output_vis.reshape(B, -1)
        output_flat_text = output_text.reshape(B, -1)
        
        output_flat = torch.cat([output_flat_vis, output_flat_text], dim=-1)
        # --- 8. 后续预测逻辑 (保持不变) ---

        output_mid = self.relu(self.predict_linear_1(output_flat))
        
        label = self.label_embedding_linear(retrieved_label_list.float()).squeeze(1)
        combined_feat = torch.cat([output_mid, label], dim=1)

        lambda_ = self.lambda_layer(combined_feat) + 1e-6
        pi_logits = self.mixture_logits_layer(combined_feat)
        mu = self.gauss_mu(combined_feat)
        sigma = self.gauss_sigma(combined_feat) + 1e-6

        if self.signal == 0:
            with torch.no_grad():
                pi_logits[:, 0] = -1e9

        return pi_logits, lambda_, mu, sigma, 0