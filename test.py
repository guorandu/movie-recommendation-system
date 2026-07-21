import pandas as pd

# 加载数据
ratings = pd.read_csv('ml-latest-small/ratings.csv')
movies = pd.read_csv('ml-latest-small/movies.csv')

# 1. 查看评分数据的前 5 行
print("--- 评分数据 (Ratings) ---")
print(ratings.head())

# 2. 查看电影数据的前 5 行
print("\n--- 电影数据 (Movies) ---")
print(movies.head())

# 3. 统计基本信息
print(f"\n总共有 {ratings['userId'].nunique()} 位用户")
print(f"总共有 {ratings['movieId'].nunique()} 部电影被评分")
print(f"总评分交互记录：{len(ratings)} 条")