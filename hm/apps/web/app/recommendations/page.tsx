"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ChevronRight, Sparkles } from "lucide-react";
import { AiRecommendationItem, Product } from "@/lib/types";
import { getAiRecommendationsForYou } from "@/lib/api";
import { AUDIENCES } from "@/lib/labels";
import { ProductCard } from "@/components/product-card";
import { ProductDetailModal } from "@/components/product-detail-modal";
import { useAuth } from "@/lib/context";

const STEP = 20;
const FETCH_LIMIT = 100; // the recommender returns at most 100 ranked items per request

export default function RecommendationsPage() {
  const { user, loading: authLoading } = useAuth();
  const [recs, setRecs] = useState<AiRecommendationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [audience, setAudience] = useState<string | null>(null);
  const [visible, setVisible] = useState(STEP);
  const [selected, setSelected] = useState<Product | null>(null);

  // reload once the login state is known: signed-in shoppers get a list based on their cart/orders
  useEffect(() => {
    if (authLoading) return;
    setLoading(true);
    getAiRecommendationsForYou(FETCH_LIMIT)
      .then(setRecs)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [authLoading, user?.id]);

  const filtered = useMemo(
    () => (audience ? recs.filter((r) => r.product.audience === audience) : recs),
    [recs, audience]
  );
  const shown = filtered.slice(0, visible);
  const audiences = AUDIENCES.filter((a) => recs.some((r) => r.product.audience === a.key));

  const pill = (active: boolean) =>
    `px-4 h-9 rounded-full text-[12px] font-medium whitespace-nowrap border transition-colors ${
      active ? "bg-slate-950 text-white border-slate-950" : "bg-white text-slate-700 border-slate-200 hover:border-slate-400"
    }`;

  return (
    <div className="flex-1">
      {/* HEADER BAND */}
      <div className="bg-gradient-to-br from-sand-200 via-sand-100 to-camel-100 border-b border-slate-200">
        <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14">
          <nav className="flex items-center gap-1.5 text-[12px] text-slate-500 mb-5">
            <Link href="/" className="hover:text-slate-900">
              Trang chủ
            </Link>
            <ChevronRight className="w-3 h-3" />
            <span className="text-slate-900">Gợi ý cho bạn</span>
          </nav>
          <span className="eyebrow text-camel-700 flex items-center gap-2">
            <Sparkles className="w-3.5 h-3.5" /> Cá nhân hóa
          </span>
          <h1 className="font-display text-[40px] sm:text-[52px] font-medium text-slate-950 leading-[1.05] mt-4">
            Gợi ý dành riêng cho bạn
          </h1>
          <p className="text-[14px] text-slate-700 mt-4 max-w-xl leading-relaxed">
            {user
              ? "Danh sách được xếp hạng theo giỏ hàng và các đơn gần đây của bạn."
              : "Đăng nhập và thêm sản phẩm vào giỏ để danh sách phù hợp hơn với gu của bạn. Hiện đây là những món đang được ưa chuộng."}
          </p>
        </div>
      </div>

      <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 py-10">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
          <div className="flex gap-2 overflow-x-auto no-scrollbar">
            <button
              onClick={() => {
                setAudience(null);
                setVisible(STEP);
              }}
              className={pill(audience === null)}
            >
              Tất cả ({recs.length})
            </button>
            {audiences.map((a) => (
              <button
                key={a.key}
                onClick={() => {
                  setAudience(a.key);
                  setVisible(STEP);
                }}
                className={pill(audience === a.key)}
              >
                {a.label}
              </button>
            ))}
          </div>
          {!loading && (
            <p className="text-[12px] text-slate-500">
              Hiển thị <strong className="text-slate-900">{shown.length}</strong> / {filtered.length} gợi ý
            </p>
          )}
        </div>

        {loading ? (
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4 sm:gap-5">
            {Array.from({ length: 10 }).map((_, n) => (
              <div key={n} className="aspect-[4/6] rounded-xl bg-white animate-pulse shadow-card" />
            ))}
          </div>
        ) : filtered.length === 0 ? (
          <div className="py-20 text-center bg-white rounded-xl shadow-card">
            <h3 className="font-display text-[22px] text-slate-950 mb-1">Chưa có gợi ý phù hợp</h3>
            <p className="text-[13px] text-slate-500">Thử bỏ bộ lọc hoặc quay lại sau.</p>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4 sm:gap-5">
              {shown.map((r) => (
                <ProductCard
                  key={r.product.id}
                  product={r.product}
                  score={r.score}
                  isAiRecommended
                  note="Gợi ý cho bạn"
                  onOpenDetail={setSelected}
                />
              ))}
            </div>
            {visible < filtered.length && (
              <div className="flex justify-center mt-10">
                <button onClick={() => setVisible((v) => v + STEP)} className="btn-ink">
                  Xem thêm gợi ý
                </button>
              </div>
            )}
          </>
        )}
      </div>

      <ProductDetailModal
        product={selected}
        allProducts={recs.map((r) => r.product)}
        onClose={() => setSelected(null)}
        onSelectProduct={setSelected}
      />
    </div>
  );
}
