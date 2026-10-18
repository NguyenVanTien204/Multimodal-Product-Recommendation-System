"use client";

import React, { useState } from "react";
import Image from "next/image";
import { isLocalImage, productSubtitle } from "@/lib/labels";
import { Check, Heart, Scale, ShoppingBag, Sparkles, Flame, PackageCheck, PackageX } from "lucide-react";
import { Product } from "@/lib/types";
import { formatVND } from "@/lib/api";
import { useCart, useCompare, useToast } from "@/lib/context";
import { useWishlist } from "@/lib/wishlist";

interface ProductCardProps {
  product: Product;
  categoryName?: string;
  onOpenDetail?: (product: Product) => void;
  isAiRecommended?: boolean;
  score?: number;
  /** Pill on the photo ("Bán chạy", "Mới"...). Defaults to AI/low-stock/out-of-stock states. */
  badge?: string;
  /** Footer line under the button. Defaults to the stock status. */
  note?: string;
}

export function ProductCard({ product, categoryName, onOpenDetail, isAiRecommended, score, badge, note }: ProductCardProps) {
  const { addItem } = useCart();
  const { addToCompare, isCompared } = useCompare();
  const { has, toggle } = useWishlist();
  const { showToast } = useToast();
  const [isAdding, setIsAdding] = useState(false);
  const [justAdded, setJustAdded] = useState(false);
  const [imageError, setImageError] = useState(false);

  const compared = isCompared(product.id);
  const wished = has(product.id);

  const isOutOfStock = product.stock_quantity <= 0;
  const isLowStock = product.stock_quantity > 0 && product.stock_quantity <= 10;
  const sold = product.attributes?.sold_28d ?? 0;

  const handleAddToCart = async (e: React.MouseEvent) => {
    e.stopPropagation();
    if (isOutOfStock) return;
    setIsAdding(true);
    await addItem(product.id, 1);
    setIsAdding(false);
    setJustAdded(true);
    setTimeout(() => setJustAdded(false), 1800);
  };

  const handleToggleWish = (e: React.MouseEvent) => {
    e.stopPropagation();
    const added = toggle(product);
    showToast(added ? "Đã thêm vào danh sách yêu thích" : "Đã bỏ khỏi danh sách yêu thích", added ? "success" : "info");
  };

  const handleToggleCompare = (e: React.MouseEvent) => {
    e.stopPropagation();
    addToCompare(product);
  };

  const pill = badge ?? (isOutOfStock ? "Hết hàng" : isAiRecommended ? "Gợi ý" : isLowStock ? "Sắp hết" : undefined);
  const pillTone = isOutOfStock
    ? "bg-slate-200 text-slate-700"
    : isLowStock && !badge
    ? "bg-sale/10 text-sale"
    : "bg-camel-100 text-camel-800";

  let footer: React.ReactNode;
  if (note) {
    footer = (
      <>
        <Sparkles className="w-3.5 h-3.5" />
        {note}
      </>
    );
  } else if (isOutOfStock) {
    footer = (
      <>
        <PackageX className="w-3.5 h-3.5" />
        Tạm hết hàng
      </>
    );
  } else if (isLowStock) {
    footer = (
      <>
        <Flame className="w-3.5 h-3.5 text-sale" />
        Chỉ còn {product.stock_quantity} sản phẩm
      </>
    );
  } else {
    footer = (
      <>
        <PackageCheck className="w-3.5 h-3.5" />
        Sẵn hàng{sold > 0 ? ` · ${sold.toLocaleString("vi-VN")} đã bán / 28 ngày` : ""}
      </>
    );
  }

  return (
    <div
      onClick={() => onOpenDetail && onOpenDetail(product)}
      className="group relative flex flex-col bg-white rounded-xl overflow-hidden cursor-pointer shadow-card hover:shadow-lift transition-all duration-300 hover:-translate-y-0.5"
    >
      {/* IMAGE */}
      <div className="relative w-full aspect-[4/5] bg-slate-100 overflow-hidden">
        {product.image_url && !imageError ? (
          <Image
            src={product.image_url}
            alt={product.name}
            fill
            sizes="(max-width: 640px) 50vw, (max-width: 1024px) 33vw, 20vw"
            className="object-cover object-top group-hover:scale-[1.04] transition-transform duration-700"
            unoptimized={isLocalImage(product.image_url)}
            onError={() => setImageError(true)}
          />
        ) : (
          <div className="w-full h-full flex flex-col items-center justify-center text-slate-400 p-4 text-center">
            <ShoppingBag className="w-10 h-10 mb-2 stroke-1" />
            <span className="text-[11px] font-mono">{product.sku}</span>
          </div>
        )}

        {pill && (
          <span className={`absolute top-3 left-3 px-2.5 py-1 rounded-full text-[10px] font-semibold tracking-wide ${pillTone}`}>
            {pill}
          </span>
        )}

        <button
          onClick={handleToggleWish}
          aria-label={wished ? "Bỏ khỏi yêu thích" : "Thêm vào yêu thích"}
          className="absolute top-2.5 right-2.5 w-8 h-8 rounded-full bg-white/95 flex items-center justify-center shadow-sm hover:scale-110 transition-transform"
        >
          <Heart className={`w-4 h-4 ${wished ? "fill-sale text-sale" : "text-slate-700"}`} />
        </button>

        <button
          onClick={handleToggleCompare}
          aria-label={compared ? "Bỏ khỏi so sánh" : "Thêm vào so sánh"}
          title={compared ? "Bỏ khỏi so sánh" : "Thêm vào so sánh"}
          className={`absolute top-12 right-2.5 w-8 h-8 rounded-full flex items-center justify-center shadow-sm transition-all ${
            compared ? "bg-slate-950 text-white opacity-100" : "bg-white/95 text-slate-700 opacity-0 group-hover:opacity-100"
          }`}
        >
          <Scale className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* CONTENT */}
      <div className="px-3.5 pt-3 pb-3.5 flex-1 flex flex-col">
        <h3 className="text-[13px] font-semibold text-slate-900 line-clamp-1 leading-snug" title={product.name}>
          {product.name}
        </h3>
        <p className="text-[11px] text-slate-500 mt-0.5 line-clamp-1">
          {productSubtitle(product) || categoryName || product.sku}
        </p>
        <p className="font-display text-[19px] font-semibold text-slate-950 mt-2">{formatVND(Number(product.price))}</p>

        <button
          onClick={handleAddToCart}
          disabled={isOutOfStock || isAdding}
          className={`mt-3 w-full h-10 rounded-[3px] text-[12px] font-semibold flex items-center justify-center gap-2 transition-colors ${
            justAdded
              ? "bg-camel-700 text-white"
              : isOutOfStock
              ? "bg-slate-100 text-slate-400 cursor-not-allowed"
              : "bg-slate-950 hover:bg-camel-800 text-white"
          }`}
        >
          {justAdded ? (
            <>
              <Check className="w-4 h-4" /> Đã thêm
            </>
          ) : isOutOfStock ? (
            "Hết hàng"
          ) : (
            <>
              <ShoppingBag className="w-4 h-4" /> Thêm nhanh
            </>
          )}
        </button>

        <p className="mt-2.5 pt-2.5 border-t border-slate-100 flex items-center justify-center gap-1.5 text-[11px] text-slate-500">
          {footer}
        </p>
      </div>
    </div>
  );
}
