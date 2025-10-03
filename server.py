from fastapi import FastAPI
import uvicorn
from recommender import VAERecommender
from pydantic import BaseModel

app = FastAPI()
model_path = "/Users/deekshith/Documents/Projects/VAE/14.pt"
mapping_path = "/Users/deekshith/Documents/Projects/VAE/data/pro_sg/unique_sid.txt"
books_path = "/Users/deekshith/Documents/Projects/VAE/data/books.csv"
model = VAERecommender(model_path, mapping_path, books_path)

class RecomQuery(BaseModel):
    user_interactions: list[str]
    n_recommendations: int

class Recommendation(BaseModel):
    book_id: str
    book_title: str
    score: float
    
class RecomResponse(BaseModel):
    recommendations: list[Recommendation]

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/books")

@app.get("/recommend", response_model=RecomResponse)
async def get_recommendations(query: RecomQuery):
   return model.recommend(query.user_interactions, query.n_recommendations)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)