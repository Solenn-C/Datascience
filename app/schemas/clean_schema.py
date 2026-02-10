from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class RequestMeta(BaseModel):
    dataset_id: Optional[str] = None
    schema_version: str = "1.0"

class CleanParams(BaseModel):
    impute_strategy: str = "mean"  # [cite: 42]
    outlier_strategy: str = "clip" # [cite: 43]
    categorical_strategy: str = "one_hot" # [cite: 44]

class CleanFitRequest(BaseModel):
    meta: RequestMeta
    data: List[Dict[str, Any]]
    params: CleanParams

class StandardResponse(BaseModel):
    meta: Dict[str, Any]
    result: Any
    report: Dict[str, Any]
    artifacts: Dict[str, Any] = {}