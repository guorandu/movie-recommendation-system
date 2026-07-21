# app/main.py
from fastapi import FastAPI, Query
from app.services.recommender import pipeline_recommender

app = FastAPI(title="Industrial Multi-Stage Recommender Engine")

@app.get("/api/v2/recommend")
def recommend_pipeline(
    user_id: int = Query(..., ge=1),
    top_n: int = Query(10, ge=1, le=50)
):
    results = pipeline_recommender.pipeline(user_id=user_id, top_n=top_n)
    return {
        "status": "success",
        "user_id": user_id,
        "pipeline": ["Retrieval(Multi-source)", "CoarseRank(Faiss)", "DeepRank(DeepFM)", "ReRank(MMR)"],
        "count": len(results),
        "data": results
    }