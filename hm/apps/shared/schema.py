"""Names shared by the indexer (writes Qdrant) and the search code (reads it): collections, vector names, payload fields."""
from __future__ import annotations

import os

# Image and text embeddings share one latent space (Jina CLIP v2, Matryoshka-cut to 512-d for H&M), so they live as two
# named vectors on one point of the products collection; reviews carry only the text vector.
VECTOR_IMAGE = "image"
VECTOR_TEXT = "text"
VECTOR_SIZE = int(os.environ.get("DATN_VECTOR_SIZE", "512"))

PRODUCTS_COLLECTION = os.environ.get("DATN_PRODUCTS_COLLECTION", "hm_products")
REVIEWS_COLLECTION = os.environ.get("DATN_REVIEWS_COLLECTION", "hm_reviews")

# Payload field the "popular products" fallback sorts by (needs an integer payload index).
POPULARITY_KEY = os.environ.get("DATN_POPULARITY_KEY", "sold_28d")

# Rate used to read an English "under $100" as VND, the currency the shop displays.
USD_TO_VND = 25_000

# `products` payload. Point id == Postgres products.id == items.parquet row + 1.
P_PRODUCT_ID = "product_id"
P_ITEM_ID = "item_id"  # H&M article_id == Postgres sku -- the id the recommender uses
P_TITLE = "title"
P_CATEGORY_ID = "category_id"  # shop category (Postgres)
P_CATEGORY_SLUG = "category_slug"
P_PRICE = "price"  # VND, as displayed by the shop
P_PRICE_ESTIMATED = "price_estimated"  # True: H&M publishes no price, the shown one is normalised from sales
P_IMAGE_URL = "image_url"
P_DESCRIPTION = "description"
P_REVIEW_COUNT = "review_count"
P_AVG_RATING = "avg_rating"
P_AUDIENCE = "audience"  # women | men | divided | kids | baby | other (derived from section_name)
P_PRODUCT_TYPE = "product_type"
P_PRODUCT_GROUP = "product_group"
P_COLOUR = "colour"
P_APPEARANCE = "appearance"
P_SECTION = "section"
P_DEPARTMENT = "department"
P_REVIEWS_MOCK = "reviews_are_mock"  # True: the rating/reviews of this product are borrowed demo data
P_SOLD_28D = "sold_28d"  # units sold in the 28 days before the shop clock (best-seller signal)

# `reviews` payload.
R_PRODUCT_ID = "product_id"
R_ITEM_ID = "item_id"
R_RATING = "rating"
R_HELPFUL = "helpful_vote"
R_VERIFIED = "verified_purchase"
R_TITLE = "title"
R_TEXT = "text"
R_IS_MOCK = "is_mock"  # True: review borrowed from another catalog (H&M has no review text)
