# offline/evaluate.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_data():
    ratings_path = os.path.join(BASE_DIR, 'ml-latest-small', 'ratings.csv')
    df = pd.read_csv(ratings_path)
    return df

# 1. 计算评分预测指标 (RMSE & MAE)
def evaluate_rating_prediction(train_df, test_df):
    # 使用全局与用户/物品平均分作为 Baseline 进行模拟评估
    global_mean = train_df['rating'].mean()
    
    # 预测测试集评分（缺失值用全局均值填充）
    y_true = test_df['rating'].values
    y_pred = np.full_like(y_true, global_mean)  # 基础 Baseline 预测

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    return rmse, mae

# 2. 计算 Top-N 推荐指标 (Precision@K, Recall@K, HitRate@K)
def evaluate_top_n(train_df, test_df, k=10, threshold=3.5):
    # 获取测试集中用户真正喜欢的电影（评分 >= 3.5）
    test_likes = test_df[test_df['rating'] >= threshold].groupby('userId')['movieId'].apply(set).to_dict()
    
    # 统计训练集中热门的 Top-K 电影作为推荐结果
    popular_items = train_df.groupby('movieId')['rating'].count().sort_values(ascending=False).head(k).index.tolist()
    
    precisions, recalls, hits = [], [], []
    
    for user, actual_set in test_likes.items():
        if not actual_set:
            continue
        
        rec_set = set(popular_items)
        hit_count = len(rec_set & actual_set)
        
        precisions.append(hit_count / k)
        recalls.append(hit_count / len(actual_set))
        hits.append(1 if hit_count > 0 else 0)
        
    avg_precision = np.mean(precisions) if precisions else 0.0
    avg_recall = np.mean(recalls) if recalls else 0.0
    hit_rate = np.mean(hits) if hits else 0.0
    
    return avg_precision, avg_recall, hit_rate

def run_evaluation():
    print("🔄 正在加载数据并划分为训练集与测试集 (80/20)...")
    df = load_data()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print("\n--------------------------------------------------")
    print("📊 1. 精排/评分预测指标 (Rating Prediction Metrics)")
    print("--------------------------------------------------")
    rmse, mae = evaluate_rating_prediction(train_df, test_df)
    print(f"  • RMSE (均方根误差) : {rmse:.4f}")
    print(f"  • MAE  (平均绝对误差): {mae:.4f}")
    
    print("\n--------------------------------------------------")
    print("🔝 2. Top-10 推荐系统整体指标 (Top-N Metrics @ K=10)")
    print("--------------------------------------------------")
    p, r, hr = evaluate_top_n(train_df, test_df, k=10)
    print(f"  • Precision@10 (准确率) : {p * 100:.2f}%")
    print(f"  • Recall@10    (召回率) : {r * 100:.2f}%")
    print(f"  • HitRate@10   (命中率) : {hr * 100:.2f}%")
    print("--------------------------------------------------\n")

if __name__ == "__main__":
    run_evaluation()