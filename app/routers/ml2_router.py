from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.ml2_service import ML2Service
from typing import List, Dict, Any

router = APIRouter(prefix="/ml2", tags=["TP5 - ML Avancé"])
service = ML2Service()

# --- Schémas de données ---
class TuneRequest(BaseModel):
    dataset_id: str
    model_type: str 
    search: str     
    cv: int = 3
    data: List[Dict[str, Any]]

class PermutationRequest(BaseModel):
    model_id: str
    data: List[Dict[str, Any]]
    n_repeats: int = 5

class ExplainRequest(BaseModel):
    model_id: str
    instance: Dict[str, Any]

# --- Endpoints ---

@router.post("/tune")
async def tune_model(req: TuneRequest):
    return service.tune_model(req.data, req.model_type, req.search, req.cv)

@router.get("/feature-importance/{model_id}")
async def get_feature_importance(model_id: str):
    return service.get_feature_importance(model_id)

@router.post("/permutation-importance")
async def get_permutation_importance(req: PermutationRequest):
    return service.get_permutation_importance(req.model_id, req.data, req.n_repeats)

@router.post("/explain-instance")
async def explain_instance(req: ExplainRequest):
    return service.explain_instance(req.model_id, req.instance)