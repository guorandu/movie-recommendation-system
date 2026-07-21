# frontend/app.py
import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="工业级全链路推荐系统", layout="wide")

st.title("🚀 工业级全链路电影推荐系统平台")
st.caption("架构：多路召回 ➔ Faiss 粗排 ➔ DeepFM 深度精排 ➔ MMR 多样性重排")

user_id = st.sidebar.number_input("用户 ID", min_value=1, value=1)
top_n = st.sidebar.slider("推荐数量", min_value=5, max_value=20, value=10)

if st.sidebar.button("启动推荐引擎 Pipeline"):
    res = requests.get(f"http://127.0.0.1:8000/api/v2/recommend?user_id={user_id}&top_n={top_n}")
    if res.status_code == 200:
        data = res.json()
        st.success(f"Pipeline 执行成功！链路: {' ➔ '.join(data['pipeline'])}")
        
        df = pd.DataFrame(data['data'])
        df.columns = ["电影 ID", "DeepFM 精排+重排得分", "电影名称"]
        st.table(df)