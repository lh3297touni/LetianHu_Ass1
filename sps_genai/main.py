# main.py
from typing import Optional
from fastapi import FastAPI, Query
from pydantic import BaseModel

from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel

app = FastAPI(title="Bigram + Embedding API")

# Bigram
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence.",
    "we are generating text based on bigram probabilities.",
    "bigram models are simple but effective."
]
bigram_model = BigramModel(corpus)

# Embedding
emb_model = EmbeddingModel("en_core_web_md")

# 
class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

class TextReq(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "ok", "services": ["bigram", "embedding"]}

# Bigram endpoints
@app.post("/generate")
def generate_text(req: TextGenerationRequest):
    text = bigram_model.generate(req.start_word, req.length)
    return {"generated_text": text}

# Embedding endpoints
@app.get("/embedding/{word}")
def get_embedding(word: str):
    vec = emb_model.get_vector(word)
    return {"word": word, "dim": len(vec), "vector": vec}

@app.get("/similarity")
def similarity(w1: str = Query(...), w2: str = Query(...)):
    score = emb_model.similarity(w1, w2)
    return {"w1": w1, "w2": w2, "similarity": score}

@app.post("/embed_text")
def embed_text(req: TextReq):
    vec = emb_model.embed_text(req.text)
    return {"dim": len(vec), "vector": vec}
