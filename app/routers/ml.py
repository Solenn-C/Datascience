from fastapi import APIRouter
from app.services.ml_service import MLService
from pydantic import BaseModel
from typing import List, Dict, Any
from app.schemas.ml_schema import TrainRequest, PredictRequest

router = APIRouter(prefix="/ml", tags=["Machine Learning"])
service = MLService()

class TrainRequest(BaseModel):
    dataset_id: str
    data: List[Dict[str, Any]]
    model_type: str = "logreg" # ou "rf"

class PredictRequest(BaseModel):
    model_id: str
    data: List[Dict[str, Any]]

@router.post("/train")
async def train(payload: TrainRequest):
    return service.train_model(payload.data, payload.model_type, payload.dataset_id)

@router.get("/metrics/{model_id}")
async def get_metrics(model_id: str):
    info = service.get_info(model_id)
    return info.get("metrics") if "metrics" in info else info

@router.post("/predict")
async def predict(payload: PredictRequest):
    return service.predict(payload.model_id, payload.data)

@router.get("/model-info/{model_id}")
async def get_model_info(model_id: str):
    return service.get_info(model_id)