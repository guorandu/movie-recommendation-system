# app/services/re_ranking.py
import numpy as np

class MaximalMarginalRelevanceReRanker:
    """
    MMR 重排算法：在保证高精排得分的同时，对相似内容进行打散与多样性惩罚
    """
    def __init__(self, lambda_param: float = 0.7):
        # lambda_param: 0~1 之间。越接近 1 越偏向原始精排得分，越接近 0 越偏向多样性
        self.lambda_param = lambda_param

    def rerank(self, ranked_items: list, item_vectors: dict, top_n: int = 10) -> list:
        if not ranked_items:
            return []

        selected = []
        candidates = ranked_items.copy()

        # 优先选取精排第一名
        selected.append(candidates.pop(0))

        while len(selected) < top_n and candidates:
            best_score = -float('inf')
            best_idx = -1

            for i, cand in enumerate(candidates):
                cand_id = cand['movie_id']
                score = cand['score']

                # 计算候选物品与已选中物品的最大相似度
                max_sim = 0.0
                if cand_id in item_vectors:
                    v1 = item_vectors[cand_id]
                    for sel in selected:
                        sel_id = sel['movie_id']
                        if sel_id in item_vectors:
                            v2 = item_vectors[sel_id]
                            sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                            if sim > max_sim:
                                max_sim = sim

                # MMR 决策公式
                mmr_score = self.lambda_param * score - (1 - self.lambda_param) * max_sim

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            selected.append(candidates.pop(best_idx))

        return selected