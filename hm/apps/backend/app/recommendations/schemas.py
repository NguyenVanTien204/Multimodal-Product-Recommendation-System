from pydantic import BaseModel


class SimilarProductOut(BaseModel):
    product_id: int
    score: float
