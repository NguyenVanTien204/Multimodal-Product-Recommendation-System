"""Offline Qdrant indexing for the H&M shop.

    python -m datn.indexing.cli index-products      # shop products (Postgres) + embeddings -> `hm_products`
    python -m datn.indexing.cli index-reviews       # borrowed demo reviews -> `reviews`, plus review_count/avg_rating on products
    python -m datn.indexing.cli info                # collection sizes

Needs DATN_VECTOR_SIZE=512 DATN_PRODUCTS_COLLECTION=hm_products (see hm/deploy/azure/README.md).
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from qdrant_client import QdrantClient

from ..retrieval import schema as S
from .hm_indexer import import_hm_reviews, index_hm_products

DEFAULT_DSN = "postgresql://mini_market:mini_market_secret_pass_2026@localhost:5432/mini_market"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="datn-index", description="Build/inspect the H&M retrieval indexes (Qdrant)")
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--pg-dsn", default=os.environ.get("DATN_PG_DSN", DEFAULT_DSN))
    sub = parser.add_subparsers(dest="cmd", required=True)

    products = sub.add_parser("index-products", help="products collection: image+text vectors + shop payload")
    products.add_argument("--serving", type=Path, default=Path("data/hm/serving"))
    products.add_argument("--recreate", action="store_true")

    reviews = sub.add_parser("index-reviews", help="demo reviews -> reviews collection + review_count/avg_rating on products")
    reviews.add_argument("--serving", type=Path, default=Path("data/hm/serving"))
    reviews.add_argument("--keep-existing", action="store_true")

    sub.add_parser("info", help="print collection sizes")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = QdrantClient(url=args.qdrant_url, timeout=120)

    if args.cmd == "index-products":
        index_hm_products(client, pg_dsn=args.pg_dsn, serving_dir=args.serving, recreate=args.recreate)
    elif args.cmd == "index-reviews":
        import_hm_reviews(client, serving_dir=args.serving, recreate=not args.keep_existing)
    else:
        for name in (S.PRODUCTS_COLLECTION, S.REVIEWS_COLLECTION):
            if client.collection_exists(name):
                info = client.get_collection(name)
                print(name, "points:", info.points_count, "status:", info.status)
            else:
                print(name, "missing")


if __name__ == "__main__":
    main()
