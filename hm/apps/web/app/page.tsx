"use client";

import React, { Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowUpDown, RefreshCw, Search, X } from "lucide-react";
import { AiRecommendationItem, Category, Product } from "@/lib/types";
import { getAiRecommendationsForYou, getCategories, getProducts } from "@/lib/api";
import { ProductCard } from "@/components/product-card";
import { ProductDetailModal } from "@/components/product-detail-modal";
import { AiChatAssistant } from "@/components/ai-chat-assistant";
import { Pagination } from "@/components/pagination";
import { Hero, PerkStrip } from "@/components/home/hero";
import { Recommended } from "@/components/home/recommended";
import { Newsletter, PromoRow } from "@/components/home/promos";
import { AUDIENCES, audienceLabel } from "@/lib/labels";

type Sort = "bestseller" | "price_asc" | "price_desc";
const SORTS: Sort[] = ["bestseller", "price_asc", "price_desc"];
const PAGE_SIZE = 24;

function HomeContent() {
  const router = useRouter();
  const params = useSearchParams();

  // audience / search / sort live in the URL so the navbar, footer and hero tiles can deep-link into the catalog
  const selectedAudience = params.get("audience");
  const submittedQuery = params.get("q") ?? "";
  const sortParam = params.get("sort") as Sort | null;
  const sortBy: Sort = sortParam && SORTS.includes(sortParam) ? sortParam : "bestseller";
  const categorySlug = params.get("category");

  const [categories, setCategories] = useState<Category[]>([]);
  const selectedCategoryId = categorySlug ? categories.find((c) => c.slug === categorySlug)?.id ?? null : null;
  const [products, setProducts] = useState<Product[]>([]);
  const [aiRecommendations, setAiRecommendations] = useState<AiRecommendationItem[]>([]);
    const [loading, setLoading] = useState(true);
  const [loadingRecs, setLoadingRecs] = useState(true);

  const [totalItems, setTotalItems] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [onlyInStock, setOnlyInStock] = useState(false);
  const [searchQuery, setSearchQuery] = useState(submittedQuery);
  const [selectedProduct, setSelectedProduct] = useState<Product | null>(null);

  // page number resets whenever a filter changes, without an extra render/fetch
  const filterKey = `${selectedAudience}|${submittedQuery}|${sortBy}|${categorySlug}`;
  const [pageState, setPageState] = useState({ key: filterKey, page: 1 });
  const currentPage = pageState.key === filterKey ? pageState.page : 1;
  const setCurrentPage = (page: number) => setPageState({ key: filterKey, page });

  useEffect(() => setSearchQuery(submittedQuery), [submittedQuery]);

  const setParam = useCallback(
    (key: "audience" | "q" | "sort" | "category", value: string | null) => {
      const next = new URLSearchParams(params.toString());
      if (value) next.set(key, value);
      else next.delete(key);
      const qs = next.toString();
      router.replace(`/${qs ? `?${qs}` : ""}#catalog`, { scroll: false });
    },
    [params, router]
  );

  // Categories, personalised recommendations and the photos used by the hero/tiles
  useEffect(() => {
    getCategories().then(setCategories).catch(console.error);

    setLoadingRecs(true);
    getAiRecommendationsForYou(12)
      .then(setAiRecommendations)
      .catch((err) => console.error("Error loading AI recommendations:", err))
      .finally(() => setLoadingRecs(false));
  }, []);

  const loadProducts = async (page: number = currentPage) => {
    try {
      setLoading(true);
      const res = await getProducts({
        q: submittedQuery || undefined,
        category_id: selectedCategoryId || undefined,
        audience: selectedAudience || undefined,
        sort: sortBy,
        page,
        page_size: PAGE_SIZE,
      });
      setProducts(res.items);
      setTotalItems(res.total);
      setTotalPages(res.total_pages);
    } catch (err) {
      console.error("Failed to load products:", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (categorySlug && categories.length === 0) return; // resolve slug -> id first
    loadProducts(currentPage);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterKey, currentPage, categorySlug ? categories.length : 0]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setParam("q", searchQuery.trim() || null);
  };

  const handleClearFilters = () => {
    setSearchQuery("");
    setOnlyInStock(false);
    router.replace("/#catalog", { scroll: false });
  };

  // sorting, category and audience filtering happen on the server (all products, not just this page)
  const displayedProducts = useMemo(
    () => (onlyInStock ? products.filter((p) => p.stock_quantity > 0) : products),
    [products, onlyInStock]
  );

  const getCategoryName = (catId: number | null) => (catId ? categories.find((c) => c.id === catId)?.name : undefined);

  const isFiltered = !!(categorySlug || submittedQuery || selectedAudience);

  const pill = (active: boolean) =>
    `px-4 h-9 rounded-full text-[12px] font-medium whitespace-nowrap border transition-colors ${
      active ? "bg-slate-950 text-white border-slate-950" : "bg-white text-slate-700 border-slate-200 hover:border-slate-400"
    }`;

  return (
    <div className="flex-1 pb-6">
      <Hero totalItems={totalItems} />
      <PerkStrip />

      {!isFiltered && (
        <>
          <Recommended recommendations={aiRecommendations} recsLoading={loadingRecs} onOpenDetail={setSelectedProduct} />
          <PromoRow />
        </>
      )}

      {/* ================= CATALOG ================= */}
      <section id="catalog" className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 pt-14 scroll-mt-20">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-5 pb-5 border-b border-slate-300">
          <div>
            <span className="eyebrow text-camel-700">Cửa hàng</span>
            <h2 className="font-display text-[34px] sm:text-[40px] font-medium text-slate-950 leading-none mt-3">
              {submittedQuery ? `Kết quả cho “${submittedQuery}”` : selectedAudience ? `Thời trang ${audienceLabel(selectedAudience)}` : "Tất cả sản phẩm"}
            </h2>
            <p className="text-[13px] text-slate-600 mt-2">
              <strong className="text-slate-900">{totalItems.toLocaleString("vi-VN")}</strong> mẫu trang phục
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <form onSubmit={handleSearchSubmit} className="relative w-full sm:w-64">
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Tìm trong cửa hàng..."
                className="w-full h-9 rounded-full bg-white border border-slate-200 focus:border-slate-900 pl-4 pr-16 text-[12px] focus:outline-none"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery("");
                    setParam("q", null);
                  }}
                  aria-label="Xóa tìm kiếm"
                  className="absolute right-9 top-0 h-9 w-6 flex items-center justify-center text-slate-400 hover:text-slate-800"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
              <button type="submit" aria-label="Tìm" className="absolute right-0 top-0 h-9 w-9 flex items-center justify-center text-slate-700">
                <Search className="w-4 h-4" />
              </button>
            </form>

            <label className="flex items-center gap-2 text-[12px] text-slate-700 cursor-pointer select-none bg-white px-3.5 h-9 rounded-full border border-slate-200 hover:border-slate-400 transition-colors">
              <input
                type="checkbox"
                checked={onlyInStock}
                onChange={(e) => setOnlyInStock(e.target.checked)}
                className="rounded-sm border-slate-300 text-slate-950 focus:ring-0"
              />
              Chỉ còn hàng
            </label>

            <div className="flex items-center gap-1.5 bg-white px-3.5 h-9 rounded-full border border-slate-200 text-[12px] text-slate-700">
              <ArrowUpDown className="w-3.5 h-3.5 text-slate-400" />
              <select
                value={sortBy}
                onChange={(e) => setParam("sort", e.target.value === "bestseller" ? null : e.target.value)}
                className="bg-transparent focus:outline-none cursor-pointer font-medium"
              >
                <option value="bestseller">Bán chạy nhất</option>
                <option value="price_asc">Giá: Thấp đến Cao</option>
                <option value="price_desc">Giá: Cao đến Thấp</option>
              </select>
            </div>

            <button
              onClick={() => loadProducts(currentPage)}
              title="Làm mới danh sách"
              aria-label="Làm mới danh sách"
              className="w-9 h-9 rounded-full bg-white border border-slate-200 hover:border-slate-400 text-slate-600 flex items-center justify-center transition-colors"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* AUDIENCE + CATEGORY FILTERS */}
        <div className="flex items-center gap-2 overflow-x-auto pt-5 no-scrollbar">
          {[{ key: null as string | null, label: "Tất cả" }, ...AUDIENCES].map((a) => (
            <button key={a.key ?? "all"} onClick={() => setParam("audience", a.key)} className={pill(selectedAudience === a.key)}>
              {a.label}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-x-5 gap-y-2 overflow-x-auto pt-4 pb-6 no-scrollbar text-[13px]">
          <button
            onClick={() => setParam("category", null)}
            className={`pb-1 whitespace-nowrap border-b-2 transition-colors ${
              !categorySlug ? "border-slate-950 text-slate-950 font-semibold" : "border-transparent text-slate-500 hover:text-slate-900"
            }`}
          >
            Tất cả danh mục
          </button>
          {categories.map((cat) => (
            <button
              key={cat.id}
              onClick={() => setParam("category", cat.slug)}
              className={`pb-1 whitespace-nowrap border-b-2 transition-colors ${
                selectedCategoryId === cat.id ? "border-slate-950 text-slate-950 font-semibold" : "border-transparent text-slate-500 hover:text-slate-900"
              }`}
            >
              {cat.name}
            </button>
          ))}
        </div>

        {/* PRODUCTS GRID */}
        {loading ? (
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4 sm:gap-5">
            {Array.from({ length: 10 }).map((_, n) => (
              <div key={n} className="aspect-[4/6] rounded-xl bg-white animate-pulse shadow-card" />
            ))}
          </div>
        ) : displayedProducts.length === 0 ? (
          <div className="py-20 text-center bg-white rounded-xl shadow-card">
            <Search className="w-10 h-10 text-slate-400 mx-auto mb-3 stroke-1" />
            <h3 className="font-display text-[22px] text-slate-950 mb-1">Không tìm thấy sản phẩm phù hợp</h3>
            <p className="text-[13px] text-slate-500 max-w-sm mx-auto">Thử từ khóa khác hoặc xóa bộ lọc hiện tại.</p>
            <button onClick={handleClearFilters} className="btn-ink mt-5 !py-3">
              Xóa bộ lọc
            </button>
          </div>
        ) : (
          <>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-4 sm:gap-5">
              {displayedProducts.map((p) => (
                <ProductCard key={p.id} product={p} categoryName={getCategoryName(p.category_id)} onOpenDetail={setSelectedProduct} />
              ))}
            </div>

            <Pagination
              currentPage={currentPage}
              totalPages={totalPages}
              totalItems={totalItems}
              pageSize={PAGE_SIZE}
              onPageChange={(newPage) => {
                setCurrentPage(newPage);
                document.getElementById("catalog")?.scrollIntoView({ behavior: "smooth" });
              }}
            />
          </>
        )}
      </section>

      <Newsletter />

      <ProductDetailModal
        product={selectedProduct}
        allProducts={products}
        onClose={() => setSelectedProduct(null)}
        onSelectProduct={(p) => setSelectedProduct(p)}
      />

      <AiChatAssistant products={products} onSelectProduct={(p) => setSelectedProduct(p)} isFloating={true} />
    </div>
  );
}

export default function HomePage() {
  // useSearchParams needs a Suspense boundary for the static build
  return (
    <Suspense fallback={null}>
      <HomeContent />
    </Suspense>
  );
}
