from fastapi import FastAPI, Request
from prometheus_client import Counter, make_asgi_app
import time

# Create FastAPI app
app = FastAPI()

# Define Prometheus counter metric
http_requests_total = Counter(
    "http_requests_total",
    "Total number of HTTP requests received, labeled by method and endpoint.",
    ["method", "endpoint"]
)

# Middleware to increment the counter
@app.middleware("http")
async def count_requests(request: Request, call_next):
    response = await call_next(request)
    http_requests_total.labels(
        method=request.method,
        endpoint=request.url.path
    ).inc()
    return response

# Simple test route
@app.get("/")
def read_root():
    return {"message": "Hello, Prometheus is tracking requests!"}

# Mount Prometheus metrics at /metrics
metric_app = make_asgi_app()
app.mount("/metrics", metric_app)