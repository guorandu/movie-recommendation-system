# offline/train.py
import os
import pickle
import pandas as pd
import numpy as np
import faiss
from surprise import SVD, Dataset, Reader

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def train_and_export():
    print("1. 加载和预处理数据...")
    ratings = pd.read_csv('ml-latest-small/ratings.csv')
    movies = pd.read_csv('ml-latest-small/movies.csv')

    # 保存电影字典映射表
    movie_dict = movies.set_index('movieId')['title'].to_dict()
    with open(f"{DATA_DIR}/movie_dict.pkl", "wb") as f:
        pickle.dump(movie_dict, f)

    print("2. 离线训练 SVD 矩阵分解模型 (精排模块)...")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset = data.build_full_trainset()
    
    svd_model = SVD(n_factors=50, random_state=42)
    svd_model.fit(trainset)
    
    with open(f"{DATA_DIR}/svd_model.pkl", "wb") as f:
        pickle.dump(svd_model, f)

    print("3. 构建物品协同过滤向量与 Faiss 索引 (粗排/召回模块)...")
    # 构建 User-Item 矩阵
    user_item = ratings.pivot(index='movieId', columns='userId', values='rating').fillna(0)
    
    movie_ids = user_item.index.values
    vectors = user_item.values.astype('float32')
    
    # 向量归一化以便计算余弦相似度
    faiss.normalize_L2(vectors)
    
    # 构建 Faiss 平面内积索引
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)
    
    # 保存索引与 MovieID 对应关系
    faiss.write_index(index, f"{DATA_DIR}/faiss_item.index")
    with open(f"{DATA_DIR}/movie_ids.pkl", "wb") as f:
        pickle.dump(movie_ids, f)

    print("离线训练与索引导出完成！")

if __name__ == "__main__":
    train_and_export()