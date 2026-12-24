"""In-memory storage with synthetic records."""

USERS = {1: {"id": 1, "name": "Sample User"}}
PRODUCTS = {"NOTEBOOK": {"unit_cents": 400, "available": 6}}


class OrderRepository:
    def get_user(self, user_id: int) -> dict | None:
        return USERS.get(user_id)

    def get_product(self, sku: str) -> dict | None:
        return PRODUCTS.get(sku)
