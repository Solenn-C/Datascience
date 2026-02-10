from fastapi import APIRouter, Body
from app.services.eda_service import EDAService
from app.schemas.clean_schema import CleanFitRequest, StandardResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import datetime

# --- 1. DÉFINITION DES SCHÉMAS (Indispensable pour FastAPI) ---
class GroupByParams(BaseModel):
    by: str
    metrics: List[str]

class GroupByRequest(BaseModel):
    meta: Any # Pour accepter ton objet meta habituel
    data: List[Dict[str, Any]]
    params: GroupByParams

# --- 2. CONFIGURATION DU ROUTER ---
router = APIRouter(prefix="/eda", tags=["EDA"])
service = EDAService()

def create_response(meta, result, report_status, artifacts={}):
    # Gestion du cas où meta serait un dictionnaire ou un objet Pydantic
    dataset_id = meta.dataset_id if hasattr(meta, 'dataset_id') else meta.get('dataset_id', 'unknown')
    return {
        "meta": {"dataset_id": dataset_id, "timestamp": str(datetime.datetime.now())},
        "result": result,
        "report": {"status": report_status},
        "artifacts": artifacts
    }

# --- 3. LES ENDPOINTS ---

@router.post("/summary", response_model=StandardResponse)
async def eda_summary(payload: CleanFitRequest):
    res = service.get_summary(payload.data)
    return create_response(payload.meta, res, "summary_complete")

@router.post("/groupby")
async def handle_groupby(payload: GroupByRequest):
    # Correction : on utilise 'service' (défini à la ligne 18)
    res = service.get_groupby(
        data=payload.data, 
        by=payload.params.by, 
        metrics=payload.params.metrics
    )
    return create_response(payload.meta, res, "groupby_complete")

@router.post("/correlation", response_model=StandardResponse)
async def eda_correlation(payload: CleanFitRequest):
    res = service.get_correlation(payload.data)
    return create_response(payload.meta, res, "correlation_complete")

@router.post("/plots", response_model=StandardResponse)
async def eda_plots(payload: CleanFitRequest):
    charts = service.get_plots(payload.data)
    return create_response(payload.meta, "Charts generated in artifacts", "plots_complete", charts)
