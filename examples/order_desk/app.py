"""FastAPI routes for synthetic user lookup and order quotes."""

from fastapi import APIRouter, FastAPI, HTTPException

from .repository import OrderRepository
from .service import OrderService, RecordNotFound

app = FastAPI()
orders = APIRouter()
service = OrderService(OrderRepository())


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@orders.get("/users/{user_id}")
async def get_user(user_id: int) -> dict:
    try:
        return service.retrieve_user(user_id)
    except RecordNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@orders.post("/orders/quote")
async def quote_order(user_id: int, sku: str, quantity: int) -> dict:
    try:
        return service.process_order(user_id, sku, quantity)
    except RecordNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


app.include_router(orders)
