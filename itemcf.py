import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. 加载数据
ratings = pd.read_csv('ml-latest-small/ratings.csv')
movies = pd.read_csv('ml-latest-small/movies.csv')

# 2. 构建 用户-电影 评分矩阵 (User-Item Matrix)
# 行是 userId，列是 movieId，值为 rating，缺失值填充为 0
user_item_matrix = ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)

print(f"评分矩阵形状: {user_item_matrix.shape} (用户数 x 电影数)")

# 3. 计算电影与电影之间的余弦相似度 (Item-Item Similarity Matrix)
# 注意：我们要计算的是“列”与“列”之间的相似度，所以传入转置矩阵 user_item_matrix.T
item_similarity = cosine_similarity(user_item_matrix.T)

# 转为 DataFrame，方便用 movieId 查询
item_similarity_df = pd.DataFrame(
    item_similarity, 
    index=user_item_matrix.columns, 
    columns=user_item_matrix.columns
)

print("电影相似度矩阵计算完成！")

# 4. 构建电影 ID 到 电影名称 的映射字典
movie_title_map = pd.Series(movies.title.values, index=movies.movieId).to_dict()

# 5. 编写推荐主逻辑
def recommend_movies(user_id, top_n=5):
    """
    为指定用户推荐 top_n 部电影
    """
    if user_id not in user_item_matrix.index:
        return f"用户 {user_id} 不存在！"
    
    # 获得该用户所有已评分的电影
    user_ratings = user_item_matrix.loc[user_id]
    watched_movies = user_ratings[user_ratings > 0] # 只要评分大于0的
    
    # 存储候选推荐电影的分数
    recommend_scores = {}
    
    for movie_id, rating in watched_movies.items():
        # 找出与当前看过电影最相似的其他电影
        similar_movies = item_similarity_df[movie_id]
        
        for sim_movie_id, sim_score in similar_movies.items():
            # 跳过用户自己已经看过/评过分的电影
            if sim_movie_id in watched_movies.index:
                continue
                
            # 加权打分 = 用户对已知电影的评分 * 电影间的相似度
            if sim_movie_id not in recommend_scores:
                recommend_scores[sim_movie_id] = 0
            recommend_scores[sim_movie_id] += rating * sim_score

    # 按推荐分数降序排序，取前 top_n 个
    sorted_recommendations = sorted(recommend_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    
    # 输出推荐结果
    print(f"\n🎯 为用户 [{user_id}] 推荐的前 {top_n} 部电影：")
    for movie_id, score in sorted_recommendations:
        title = movie_title_map.get(movie_id, "未知电影")
        print(f" - {title} (预测匹配得分: {score:.2f})")

# 6. 运行测试：给 User ID = 1 推荐 5 部电影
recommend_movies(user_id=1, top_n=5)