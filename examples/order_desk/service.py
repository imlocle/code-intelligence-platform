"""Business rules for user lookup and order processing."""

from .repository import OrderRepository


class RecordNotFound(LookupError):
    pass


class OrderService:
    def __init__(self, repository: OrderRepository):
        self.repository = repository

    def retrieve_user(self, user_id: int) -> dict:
        user = self.repository.get_user(user_id)
        if user is None:
            raise RecordNotFound("User does not exist")
        return user

    def process_order(self, user_id: int, sku: str, quantity: int) -> dict:
        """Quote an order without reserving stock."""
        self.retrieve_user(user_id)
        product = self.repository.get_product(sku)
        if product is None:
            raise RecordNotFound("Product does not exist")
        if not 1 <= quantity <= product["available"]:
            raise ValueError("Quantity is outside available stock")
        return {
            "sku": sku,
            "quantity": quantity,
            "total_cents": product["unit_cents"] * quantity,
        }
