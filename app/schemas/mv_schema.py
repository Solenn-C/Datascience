from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class PCARequest(BaseModel):
    meta: Dict[str, Any]
    data: List[Dict[str, Any]]
    n_components: int = 2
    scale: bool = True

class ClusterRequest(BaseModel):
    meta: Dict[str, Any]
    data: List[Dict[str, Any]]
    k: int = 3
    scale: bool = True