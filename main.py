from fastapi import FastAPI
from routers.temporal import router as temporal_router

app = FastAPI(
    title="Hoax Temporal Analysis API",
    description="API for trend and forecast of hoax activity using Prophet",
    version="1.0"
)

# All temporal endpoints will live under /temporal/...
app.include_router(temporal_router, prefix="/temporal")
