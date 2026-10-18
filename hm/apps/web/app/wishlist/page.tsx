"use client";

import React, { useState } from "react";
import Link from "next/link";
import { Heart } from "lucide-react";
import { Product } from "@/lib/types";
import { useWishlist } from "@/lib/wishlist";
import { ProductCard } from "@/components/product-card";
import { ProductDetailModal } from "@/components/product-detail-modal";

export default function WishlistPage() {
  const { items } = useWishlist();
  const [selected, setSelected] = useState<Product | null>(null);

  return (
    <div className="max-w-[1480px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-12 flex-1">
      <span className="eyebrow text-camel-700">Của tôi</span>
      <h1 className="font-display text-[38px] font-medium text-slate-950 mt-3">Danh sách yêu thích</h1>
      <p className="text-[13px] text-slate-600 mt-2 mb-8">
        {items.length > 0 ? `${items.length} sản phẩm bạn đã lưu trên thiết bị này.` : "Bạn chưa lưu sản phẩm nào."}
      </p>

      {items.length === 0 ? (
        <div className="py-20 text-center bg-white rounded-xl shadow-card">
          <Heart className="w-10 h-10 text-slate-400 mx-auto mb-3 stroke-1" />
          <h3 className="font-display text-[22px] text-slate-950 mb-1">Chưa có món đồ nào</h3>
          <p className="text-[13px] text-slate-500 max-w-sm mx-auto">Nhấn vào biểu tượng trái tim trên sản phẩm để lưu lại và xem sau.</p>
          <Link href="/#catalog" className="btn-ink mt-5 !py-3">
            Khám phá sản phẩm
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4 sm:gap-5">
          {items.map((p) => (
            <ProductCard key={p.id} product={p} onOpenDetail={setSelected} />
          ))}
        </div>
      )}

      <ProductDetailModal product={selected} allProducts={items} onClose={() => setSelected(null)} onSelectProduct={setSelected} />
    </div>
  );
}
