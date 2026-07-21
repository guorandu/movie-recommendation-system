# app/services/deep_ranking.py
import torch
import torch.nn as nn
import numpy as np

class SimpleDeepFM(nn.Module):
    """
    轻量化 DeepFM 架构：FM (一阶+二阶交叉) + Deep (多层感知机)
    """
    def __init__(self, num_users, num_items, embed_dim=16):
        super(SimpleDeepFM, self).__init__()
        # 1. Embedding 层
        self.user_embed = nn.Embedding(num_users, embed_dim)
        self.item_embed = nn.Embedding(num_items, embed_dim)

        # 2. Linear (FM 1阶)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # 3. Deep 模块 (FM 2阶/高阶特征交叉)
        self.deep = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, user_ids, item_ids):
        # 一阶特征得分
        fm_1st = self.global_bias + self.user_bias(user_ids) + self.item_bias(item_ids)

        # 提取二阶 Embedding
        u_emb = self.user_embed(user_ids)
        i_emb = self.item_embed(item_ids)

        # FM 2阶点乘交叉
        fm_2nd = torch.sum(u_emb * i_emb, dim=1, keepdim=True)

        # Deep 高阶交叉
        deep_in = torch.cat([u_emb, i_emb], dim=1)
        deep_out = self.deep(deep_in)

        # 融合输出预测分
        final_score = fm_1st + fm_2nd + deep_out
        return final_score.squeeze()

class DeepRanker:
    def __init__(self, feature_meta):
        self.meta = feature_meta
        self.model = SimpleDeepFM(feature_meta['num_users'], feature_meta['num_movies'])
        self.model.eval() # 生产推理模式

    def predict(self, user_id: int, candidate_movie_ids: list) -> list:
        uid_idx = self.meta['user2idx'].get(user_id, 0)
        valid_items = []
        item_indices = []

        for mid in candidate_movie_ids:
            if mid in self.meta['movie2idx']:
                valid_items.append(mid)
                item_indices.append(self.meta['movie2idx'][mid])

        if not valid_items:
            return []

        u_tensor = torch.tensor([uid_idx] * len(item_indices), dtype=torch.long)
        i_tensor = torch.tensor(item_indices, dtype=torch.long)

        with torch.no_grad():
            scores = self.model(u_tensor, i_tensor).numpy()

        # 组织精排打分结果
        results = []
        for mid, score in zip(valid_items, scores):
            results.append({"movie_id": mid, "score": float(score)})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results