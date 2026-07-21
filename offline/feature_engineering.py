# offline/feature_engineering.py
import pandas as pd
import numpy as np
import pickle
import os

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def process_features():
    print("1. 加载数据与构建特征字典...")
    ratings = pd.read_csv('ml-latest-small/ratings.csv')
    movies = pd.read_csv('ml-latest-small/movies.csv')

    # 离散特征编号映射 (ID Mapping -> Continuous Integer)
    user_ids = ratings['userId'].unique()
    movie_ids = movies['movieId'].unique()

    user2idx = {uid: i + 1 for i, uid in enumerate(user_ids)}
    movie2idx = {mid: i + 1 for i, mid in enumerate(movie_ids)}

    # 处理电影 Genre 标签 (Multi-Hot 编码基础)
    genres = set()
    for g_str in movies['genres']:
        for g in g_str.split('|'):
            genres.add(g)
    genre2idx = {g: i + 1 for i, g in enumerate(genres)}

    # 导出特征映射字典 (Feature Store 基础)
    feature_meta = {
        'user2idx': user2idx,
        'movie2idx': movie2idx,
        'genre2idx': genre2idx,
        'num_users': len(user2idx) + 1,
        'num_movies': len(movie2idx) + 1,
        'num_genres': len(genre2idx) + 1
    }

    with open(f"{DATA_DIR}/feature_meta.pkl", "wb") as f:
        pickle.dump(feature_meta, f)

    print("特征工程映射完成！")

if __name__ == "__main__":
    process_features()