from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class DependencyStatus(BaseModel):
    postgres: Literal["up", "down"]
    redis: Literal["up", "down"]


class HealthCheckResponse(BaseModel):
    success: bool = True
    status: Literal["healthy", "degraded"]
    app: str
    environment: str
    timestamp: datetime
    dependencies: DependencyStatus
