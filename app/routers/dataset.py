from fastapi import APIRouter
from pydantic import BaseModel
from app.services.dataset_service import DatasetService
import numpy as np
import pandas as pd

router = APIRouter(prefix="/dataset", tags=["Dataset"])
service = DatasetService()

class GenerateRequest(BaseModel):
    seed: int = 42
    n: int = 100
    phase: str = "eda" # "eda", "ml" ou "ml2"

@router.post("/generate")
async def generate_dataset(req: GenerateRequest):
    # 1. Fixer la seed pour la reproductibilité (crucial pour le TP5)
    np.random.seed(req.seed)
    
    # 2. Génération de la base (x1, x2, x3...)
    df, ds_id = service.generate_clean_dataset(req.seed, req.n)
    
    # 3. Logique spécifique aux phases ML (TP4) et ML2 (TP5)
    # On vérifie si la phase commence par "ml" (couvre ml et ml2)
    if req.phase.startswith("ml"):
        
        # Ajout des colonnes x4, x5, x6
        for i in range(4, 7):
            col = f"x{i}"
            if col not in df.columns:
                df[col] = np.random.uniform(0, 10, size=len(df))
        
        # Ajout de la colonne 'segment'
        if "segment" not in df.columns:
            df["segment"] = np.random.choice(["A", "B", "C"], size=len(df))
            
        # Ajout de la cible 'target'
        if "target" not in df.columns:
            # Pour ml2, on peut garder la même logique de cible
            df["target"] = np.random.choice([0, 1], size=len(df), p=[0.7, 0.3])

    # 4. Réponse conforme au sujet
    return {
        "dataset_id": ds_id,
        "columns": df.columns.tolist(),
        "data_sample": df.to_dict(orient="records") # Renvoie tout le dataset pour le training
    }