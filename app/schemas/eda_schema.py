from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# Définition du schéma pour le GroupBy
class GroupByParams(BaseModel):
    by: str
    metrics: List[str]

class GroupByRequest(BaseModel):
    meta: Any
    data: List[Dict[str, Any]]
    params: GroupByParams