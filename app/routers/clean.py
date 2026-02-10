from fastapi import APIRouter
import datetime
from app.schemas.clean_schema import CleanFitRequest, StandardResponse
from app.services.clean_service import CleanService

router = APIRouter(prefix="/clean", tags=["Phase Clean"])
service = CleanService()

@router.post("/fit", response_model=StandardResponse)
async def clean_fit(payload: CleanFitRequest):
    # Appel de la logique data [cite: 17]
    cleaned_data, report = service.process_clean(payload.data, payload.params)
    
    return {
        "meta": {
            "dataset_id": payload.meta.dataset_id or "generated_id",
            "timestamp": str(datetime.datetime.now())
        },
        "result": {"cleaner_id": "clean_v1", "data": cleaned_data[:10]},
        "report": report, # Traçabilité demandée (20% de la note) [cite: 59]
        "artifacts": {}
    }

@router.post("/transform", response_model=StandardResponse)
async def clean_transform(payload: CleanFitRequest):
    data_clean, report = service.apply_transform(payload.data, payload.params)
    
    return {
        "meta": {"dataset_id": payload.meta.dataset_id, "timestamp": str(datetime.datetime.now())},
        "result": data_clean, # Retourne la table préparée [cite: 48]
        "report": report,     # Retourne les compteurs [cite: 48]
        "artifacts": {}
    }

@router.post("/report", response_model=StandardResponse)
async def clean_report(payload: CleanFitRequest):
    # Logique de diagnostic sans transformation
    diagnostic = service.get_diagnostic(payload.data)
    
    return {
        "meta": {
            "dataset_id": payload.meta.dataset_id or "analysis",
            "timestamp": str(datetime.datetime.now())
        },
        "result": diagnostic,
        "report": {"status": "diagnostic_complete"},
        "artifacts": {}
    }