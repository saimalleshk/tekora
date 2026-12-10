from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
import os

app = FastAPI(title="Tekora Sample App")

Instrumentator().instrument(app).expose(app, endpoint="/metrics")

@app.get("/")
def health():
    return {"status": "ok", "service": "sample-app", "env": os.getenv("ENV", "dev")}

@app.get("/health")
def health_check():
    return {"status": "healthy"}
