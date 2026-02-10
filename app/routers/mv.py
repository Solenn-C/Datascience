from fastapi import APIRouter
from app.services.mv_service import MVService
from app.schemas.mv_schema import PCARequest, ClusterRequest
import datetime

router = APIRouter(prefix="/mv", tags=["Multivariate"])
service = MVService()

@router.post("/pca/fit_transform")
async def pca_fit(payload: PCARequest):
    # On passe le dataset_id au service pour le cache
    res = service.run_pca(
        payload.data, 
        payload.n_components, 
        payload.scale, 
        payload.meta.get("dataset_id")
    )
    return {"meta": payload.meta, "results": res}

@router.post("/cluster/kmeans")
async def cluster_kmeans(payload: ClusterRequest):
    # On passe le dataset_id au service pour le cache
    res = service.run_kmeans(
        payload.data, 
        payload.k, 
        payload.scale, 
        payload.meta.get("dataset_id")
    )
    return {"meta": payload.meta, "results": res}

@router.get("/report/{dataset_id}")
async def get_mv_report(dataset_id: str):
    # ROBUSTESSE : On nettoie l'ID au cas où Swagger ou le client ajoute des guillemets
    clean_id = dataset_id.strip().replace('"', '').replace("'", "")
    
    # On utilise clean_id pour chercher dans le cache
    interpretation = service.get_interpretation(clean_id)
    
    if "error" in interpretation:
        # Optionnel : On renvoie une 404 si l'ID n'existe pas dans le cache
        return interpretation
        
    return {
        "dataset_id": clean_id, # On renvoie l'ID propre
        "interpretation": interpretation,
        "status": "Analysis Complete"
    }