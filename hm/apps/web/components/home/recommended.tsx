"use client";

import React, { useEffect, useRef, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { ArrowRight, ChevronLeft, ChevronRight, Plus, Sparkles } from "lucide-react";
import { AiRecommendationItem, Product } from "@/lib/types";
import { formatVND, getProductDetail, getProducts, getSimilarProducts } from "@/lib/api";
import { isLocalImage, productSubtitle } from "@/lib/labels";
import { ProductCard } from "@/components/product-card";

type TabKey = "for-you" | "bestseller" | "value" | "premium";

const TABS: { key: TabKey; label: string; sort?: "bestseller" | "price_asc" | "price_desc"; note?: string }[] = [
  { key: "for-you", label: "Dành cho bạn" },
  { key: "bestseller", label: "Bán chạy", sort: "bestseller", note: "Đang được mua nhiều" },
  { key: "value", label: "Giá tốt", sort: "price_asc", note: "Dễ mua, dễ mặc" },
  { key: "premium", label: "Cao cấp", sort: "price_desc", note: "Chất liệu & thiết kế nổi bật" },
];

const SUBTITLE: Record<TabKey, string> = {
  "for-you": "Tuyển chọn dựa trên phong cách và lịch sử mua sắm của bạn.",
  bestseller: "Những món đang được mua nhiều nhất trong 28 ngày qua.",
  value: "Món đồ đẹp với mức giá dễ chịu.",
  premium: "Các thiết kế cao cấp nổi bật của mùa này.",
};

interface Props {
  recommendations: AiRecommendationItem[];
  recsLoading: boolean;
  onOpenDetail: (p: Product) => void;
}

export function Recommended({ recommendations, recsLoading, onOpenDetail }: Props) {
  const hasRecs = recommendations.length > 0;
  const [tab, setTab] = useState<TabKey>("bestseller");
  const [lists, setLists] = useState<Partial<Record<TabKey, Product[]>>>({});
  const [pairs, setPairs] = useState<Product[]>([]);
  const scroller = useRef<HTMLDivElement>(null);

  // Personalised tab is the default as soon as we know the shopper has recommendations.
  useEffect(() => {
    if (hasRecs) setTab("for-you");
  }, [hasRecs]);

  const tabs = hasRecs ? TABS : TABS.filter((t) => t.key !== "for-you");

  // Lazily load the non-personalised tabs (12 items each).
  useEffect(() => {
    const def = TABS.find((t) => t.key === tab);
    if (!def?.sort || lists[tab]) return;
    let cancelled = false;
    getProducts({ sort: def.sort, page_size: 12 })
      .then((res) => !cancelled && setLists((prev) => ({ ...prev, [tab]: res.items })))
      .catch(console.error);
    return () => {
      cancelled = true;
    };
  }, [tab, lists]);

  const items: { product: Product; score?: number }[] =
    tab === "for-you"
      ? recommendations.map((r) => ({ product: r.product, score: r.score }))
      : (lists[tab] ?? []).map((p) => ({ product: p }));

  const top = items[0]?.product;
  const rest = items.slice(1);

  // "Pairs well with": similar products of the featured item.
  useEffect(() => {
    setPairs([]);
    if (!top) return;
    let cancelled = false;
    getSimilarProducts(top.id, 3)
      .then((sims) => Promise.all(sims.slice(0, 3).map((s) => getProductDetail(s.product_id).catch(() => null))))
      .then((ps) => !cancelled && setPairs(ps.filter(Boolean) as Product[]))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [top?.id]);

  // "For you" has its own long page; the other tabs open the catalog sorted the same way.
  const viewAllHref =
    tab === "for-you" ? "/recommendations" : `/?sort=${TABS.find((t) => t.key === tab)?.sort ?? "bestseller"}#catalog`;

  const scrollBy = (dir: 1 | -1) => scroller.current?.scrollBy({ left: dir * 480, behavior: "smooth" });

  if (recsLoading && !hasRecs && !lists.bestseller) return null;

  return (
    <section className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 pt-12 pb-4">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-5 mb-6">
        <div>
          <h2 className="font-display text-[34px] sm:text-[40px] font-medium text-slate-950 leading-none">
            {hasRecs ? "Gợi ý cho bạn" : "Mua sắm nổi bật"}
          </h2>
          <p className="text-[13px] text-slate-600 mt-2">{SUBTITLE[tab]}</p>
        </div>

        <div className="flex items-center gap-3 justify-between lg:justify-end">
          <div className="flex gap-2 overflow-x-auto no-scrollbar">
            {tabs.map((t) => (
              <button
                key={t.key}
                onClick={() => setTab(t.key)}
                className={`px-4 h-9 rounded-full text-[12px] font-medium whitespace-nowrap border transition-colors ${
                  tab === t.key
                    ? "bg-slate-950 text-white border-slate-950"
                    : "bg-white text-slate-700 border-slate-200 hover:border-slate-400"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
          <Link
            href={viewAllHref}
            className="hidden md:inline-flex items-center gap-1.5 h-9 px-4 rounded-full bg-slate-950 text-white text-[12px] font-medium hover:bg-camel-800 transition-colors whitespace-nowrap"
          >
            Xem tất cả <ArrowRight className="w-3.5 h-3.5" />
          </Link>
          <div className="hidden sm:flex gap-2">
            {[-1, 1].map((d) => (
              <button
                key={d}
                onClick={() => scrollBy(d as 1 | -1)}
                aria-label={d < 0 ? "Trước" : "Sau"}
                className="w-9 h-9 rounded-full bg-white border border-slate-200 hover:border-slate-900 flex items-center justify-center transition-colors"
              >
                {d < 0 ? <ChevronLeft className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,360px)_minmax(0,1fr)] gap-5">
        {/* FEATURED TOP PICK */}
        <div className="relative min-h-[420px] lg:min-h-[470px] overflow-hidden rounded-xl bg-slate-200 group">
          {top ? (
            <>
              {top.image_url && (
                <Image
                  src={top.image_url}
                  alt={top.name}
                  fill
                  sizes="(min-width:1024px) 360px, 100vw"
                  className="object-cover object-top group-hover:scale-105 transition-transform duration-1000"
                  unoptimized={isLocalImage(top.image_url)}
                />
              )}
              <div className="absolute inset-0 bg-gradient-to-t from-slate-950/80 via-slate-950/10 to-slate-950/25" />
              <span className="absolute top-4 right-4 px-3 py-1 rounded-full bg-white text-slate-900 text-[10px] font-semibold">
                {tab === "for-you" ? "Hợp gu nhất" : "Nổi bật nhất"}
              </span>
              <div className="absolute inset-x-0 bottom-0 p-6 text-white">
                <span className="eyebrow text-white/80">{tab === "for-you" ? "Lựa chọn hàng đầu" : "Top pick"}</span>
                <h3 className="font-display text-[28px] leading-[1.1] font-medium mt-3 line-clamp-3">{top.name}</h3>
                <p className="text-[12px] text-white/80 mt-1.5 line-clamp-1">{productSubtitle(top)}</p>
                <p className="font-display text-[22px] mt-3">{formatVND(Number(top.price))}</p>
                <button onClick={() => onOpenDetail(top)} className="mt-4 btn-ghost !py-3">
                  Xem sản phẩm <ArrowRight className="w-4 h-4" />
                </button>

                {pairs.length > 0 && (
                  <div className="mt-5 flex items-center gap-3 bg-white/95 text-slate-900 rounded-xl p-2.5">
                    <span className="text-[11px] font-medium leading-tight w-[64px] shrink-0 pl-1">Phối cùng</span>
                    <div className="flex gap-2 flex-1">
                      {pairs.map((p) => (
                        <button
                          key={p.id}
                          onClick={() => onOpenDetail(p)}
                          title={p.name}
                          className="relative w-[54px] h-[64px] rounded-md overflow-hidden bg-slate-100 border border-slate-200 hover:border-slate-900 transition-colors"
                        >
                          {p.image_url && (
                            <Image src={p.image_url} alt={p.name} fill sizes="54px" className="object-cover" unoptimized={isLocalImage(p.image_url)} />
                          )}
                        </button>
                      ))}
                    </div>
                    <button
                      onClick={() => onOpenDetail(top)}
                      aria-label="Xem thêm gợi ý phối đồ"
                      className="w-8 h-8 rounded-full border border-slate-300 flex items-center justify-center hover:bg-slate-950 hover:text-white transition-colors shrink-0"
                    >
                      <Plus className="w-4 h-4" />
                    </button>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="absolute inset-0 animate-pulse bg-slate-200" />
          )}
        </div>

        {/* CARD RAIL */}
        <div
          ref={scroller}
          className="flex gap-4 overflow-x-auto snap-x snap-mandatory no-scrollbar pb-2 -mr-4 pr-4 sm:mr-0 sm:pr-0"
        >
          {items.length === 0
            ? [1, 2, 3, 4].map((n) => <div key={n} className="shrink-0 w-[250px] h-[440px] rounded-xl bg-white animate-pulse" />)
            : rest.map(({ product, score }) => (
                <div key={`${tab}-${product.id}`} className="snap-start shrink-0 w-[200px] sm:w-[250px]">
                  <ProductCard
                    product={product}
                    onOpenDetail={onOpenDetail}
                    isAiRecommended={tab === "for-you"}
                    score={score}
                    badge={tab === "bestseller" ? "Bán chạy" : undefined}
                    note={
                      tab === "for-you"
                        ? "Gợi ý cho bạn"
                        : TABS.find((t) => t.key === tab)?.note
                    }
                  />
                </div>
              ))}
        </div>
      </div>

      <Link href={viewAllHref} className="md:hidden btn-ink w-full mt-4 !py-3">
        Xem tất cả <ArrowRight className="w-4 h-4" />
      </Link>

      {tab === "for-you" && (
        <p className="mt-4 text-[11px] text-slate-500 flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-camel-600" /> Danh sách này thay đổi theo những gì bạn xem, thích và trò chuyện với Stylist AI.
        </p>
      )}
    </section>
  );
}
