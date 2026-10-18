"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { Product } from "./types";

/**
 * Wishlist kept in the browser only (localStorage): there is no wishlist endpoint on the backend, and the
 * like/dislike signal of the assistant's taste memory is a different thing (it needs a login and feeds the model).
 * Products are stored as snapshots so the /wishlist page renders without extra requests.
 */
const KEY = "shopsense_wishlist_v1";

interface WishlistContextType {
  items: Product[];
  count: number;
  has: (productId: number) => boolean;
  toggle: (product: Product) => boolean; // returns true when the product is now in the wishlist
  remove: (productId: number) => void;
}

const WishlistContext = createContext<WishlistContextType>({
  items: [],
  count: 0,
  has: () => false,
  toggle: () => false,
  remove: () => {},
});

export function WishlistProvider({ children }: { children: React.ReactNode }) {
  const [items, setItems] = useState<Product[]>([]);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(KEY);
      if (raw) setItems(JSON.parse(raw));
    } catch {
      /* private mode / corrupted value: start empty */
    }
  }, []);

  const persist = (next: Product[]) => {
    try {
      localStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      /* quota / private mode: keep in memory only */
    }
  };

  const has = useCallback((id: number) => items.some((p) => p.id === id), [items]);

  const toggle = (product: Product) => {
    const exists = items.some((p) => p.id === product.id);
    const next = exists ? items.filter((p) => p.id !== product.id) : [product, ...items];
    setItems(next);
    persist(next);
    return !exists;
  };

  const remove = (id: number) => {
    const next = items.filter((p) => p.id !== id);
    setItems(next);
    persist(next);
  };

  return (
    <WishlistContext.Provider value={{ items, count: items.length, has, toggle, remove }}>
      {children}
    </WishlistContext.Provider>
  );
}

export const useWishlist = () => useContext(WishlistContext);
