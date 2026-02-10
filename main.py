from fastapi import FastAPI
from app.routers import dataset, clean, eda , mv, ml, ml2_router

app = FastAPI(title="Data Scientist")

app.include_router(dataset.router)
app.include_router(clean.router)# Active le TP1
app.include_router(eda.router) # Active le TP2
app.include_router(mv.router) # Active le TP3
app.include_router(ml.router)# Active le TP4
app.include_router(ml2_router.router)# Active le TP5

@app.get("/")
async def root():
    return {"message": "API Data Science"}