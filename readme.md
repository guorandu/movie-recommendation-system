# 🚀 工业级全链路电影推荐系统平台

这是一个基于 **Python + FastAPI + Streamlit** 搭建的端到端工业级推荐系统平台。系统完整实现了现代推荐引擎的标准四阶段架构：**多路召回 (Retrieval) ➔ 向量粗排 (Coarse Ranking) ➔ 深度精排 (Deep Ranking) ➔ 多样性重排 (Re-Ranking)**。

---

## 💡 核心系统架构

系统采用离线批处理与在线实时服务相结合的经典架构：

```text
[ 原始数据 (MovieLens) ]
       │
       ├──> [ 离线特征工程 & ID 映射 (feature_engineering.py) ]
       └──> [ 离线模型训练 (SVD / Faiss 向量索引) (train.py) ]
                               │
                               ▼
                   [ 离线产物 / Feature Store (data/) ]
                               │
                               ▼
[ 在线 API 服务 (FastAPI) ] ◄───► [ 实时推荐流水线 Pipeline ]
       │                         ├── 1. 多路召回 (Multi-Source Retrieval)
       │                         ├── 2. Faiss 向量相似度粗排
       │                         ├── 3. DeepFM 深度学习模型精排
       │                         └── 4. MMR (最大边际收益) 多样性重排打散
       ▼
[ Web 交互前端 (Streamlit) ]


🛠️ 技术栈
核心语言: Python 3.9+

离线计算与特征工程: Pandas, NumPy, Scikit-Surprise

向量检索 (粗排): Faiss (Facebook AI Similarity Search)

深度学习精排: PyTorch (DeepFM 模型实现)

后端 API 服务: FastAPI, Uvicorn, Pydantic

前端可视化: Streamlit

📁 项目结构
Plaintext
recomm/
├── data/                       # 离线数据与导出的模型索引产物 (由离线脚本自动生成)
│   ├── feature_meta.pkl        # 特征编码与元数据字典
│   ├── faiss_item.index        # Faiss 物品向量索引
│   ├── svd_model.pkl           # SVD 矩阵分解模型
│   └── ...
├── ml-latest-small/            # MovieLens 原始数据集
├── offline/                    # 离线处理模块
│   ├── feature_engineering.py  # 特征构建与离散 ID 映射
│   └── train.py                # 离线模型训练与 Faiss 索引构建
├── app/                        # 在线后端服务 (FastAPI)
│   ├── main.py                 # API 服务入口
│   ├── schemas.py              # 数据校验模型
│   └── services/               # 推荐引擎核心服务
│       ├── recommender.py      # 全流水线串联组件 (Pipeline)
│       ├── deep_ranking.py     # DeepFM 精排推理引擎
│       └── re_ranking.py       # MMR 重排打散算法
├── frontend/                   # 可视化前端 (Streamlit)
│   └── app.py                  # 交互式推荐 Web 页面
└── README.md

1、环境准备
# 克隆项目（或进入项目目录）
cd recomm

# 安装所需依赖
pip install pandas numpy scikit-surprise faiss-cpu torch fastapi uvicorn pydantic requests streamlit

2、离线pipeline
# 1. 运行特征工程脚本
python offline/feature_engineering.py

# 2. 运行离线模型训练与索引构建
python offline/train.py

3、启动在线api
uvicorn app.main:app --reload --port 8000

4、前端可视化
streamlit run frontend/app.py
启动后浏览器将自动打开 http://localhost:8501，即可在界面中体验实时推荐流水线！

🎯 核心亮点
工业级标准链路：完整实现了全链路推荐流程，具备良好的可扩展性与模块解耦。

高性能向量召回：基于 Faiss 实现了毫秒级的物品近邻（ANN）相似度粗排检索。

深度学习精排：结合 CTR 预估经典模型 DeepFM，兼顾一阶线性特征、二阶特征交叉与高阶隐式特征学习。

多样性与去重：采用 MMR (Maximal Marginal Relevance) 算法，平衡推荐结果的高相关性与多样性，避免同质化推荐。