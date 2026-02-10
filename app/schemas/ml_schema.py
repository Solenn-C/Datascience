from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class TrainRequest(BaseModel):
    dataset_id: str = Field(..., example="8f7be874-3465-4bd0-acad-5c7b97fa0bc4")
    # Liste de dictionnaires contenant x1..x6, segment et target
    data: List[Dict[str, Any]] 
    # Restriction du choix du modèle via une valeur par défaut ou un littéral
    model_type: str = Field("logreg", pattern="^(logreg|rf)$", description="Type de modèle : logreg ou rf")

class PredictRequest(BaseModel):
    model_id: str = Field(..., description="L'UUID du modèle entraîné")
    # Liste de dictionnaires contenant x1..x6 et segment (SANS target)
    data: List[Dict[str, Any]]

class ModelInfoResponse(BaseModel):
    model_id: str
    model_type: str
    dataset_id: str
    date: str
    features: List[str]
    metrics: Dict[str, float]
    params: Dict[str, Any]