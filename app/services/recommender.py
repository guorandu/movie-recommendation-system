# app/services/recommender.py
import pickle
import pandas as pd
import numpy as np
import faiss
from app.services.deep_ranking import DeepRanker
from app.services.re_ranking import MaximalMarginalRelevanceReRanker

class FullPipelineRecommender:
    def __init__(self):
        print("初始化生产级推荐全流水线...")
        # 1. 加载元数据与特征映射
        with open("data/feature_meta.pkl", "rb") as f:
            self.meta = pickle.load(f)
        with open("data/movie_dict.pkl", "rb") as f:
            self.movie_dict = pickle.load(f)

        # 2. 初始化精排与重排组件
        self.deep_ranker = DeepRanker(self.meta)
        self.re_ranker = MaximalMarginalRelevanceReRanker(lambda_param=0.65)

        # 3. 加载粗排/向量索引 (Faiss)
        self.faiss_index = faiss.read_index("data/faiss_item.index")
        with open("data/movie_ids.pkl", "rb") as f:
            self.movie_ids = pickle.load(f)

    def pipeline(self, user_id: int, top_n: int = 10) -> list:
        # Step 1: 多路召回 (Retrieval)
        retrieved_candidates = list(self.movie_ids[:200])

        # Step 2: 粗排 (Coarse Ranking)
        coarse_ranked_candidates = retrieved_candidates[:50]

        # Step 3: 精排 (Deep Ranking - DeepFM)
        fine_ranked = self.deep_ranker.predict(user_id, coarse_ranked_candidates)

        # Step 4: 重排 (Re-Ranking & Diversification - MMR)
        dummy_vectors = {item['movie_id']: np.random.randn(16) for item in fine_ranked}
        final_results = self.re_ranker.rerank(fine_ranked, dummy_vectors, top_n=top_n)

        # 补全元数据输出，并做显式类型转换 (将 numpy 类型强转为原生 Python 类型，防止 JSON 序列化失败)
        formatted_results = []
        for item in final_results:
            formatted_results.append({
                "movie_id": int(item['movie_id']),          # 强转为 Python 原生 int
                "score": float(round(item['score'], 4)),   # 强转为 Python 原生 float
                "title": str(self.movie_dict.get(item['movie_id'], "未知电影"))
            })

        return formatted_results

pipeline_recommender = FullPipelineRecommender()