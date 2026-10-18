"use client";

import React from "react";
import Image from "next/image";
import Link from "next/link";
import { ArrowRight, Truck, RotateCcw, CreditCard, ShieldCheck } from "lucide-react";

/**
 * Editorial photos (Unsplash, free licence) in public/img: catalog photos are flat-lay product shots that look poor
 * at banner size, so the hero and category tiles use lifestyle photography instead. See public/img/CREDITS.md.
 */
export const HERO_IMAGES = {
  heroWomen: "/img/hero-women.jpg",
  heroMen: "/img/hero-men.jpg",
  women: "/img/tile-women.jpg",
  men: "/img/tile-men.jpg",
  kids: "/img/tile-kids.jpg",
  accessories: "/img/tile-accessories.jpg",
  occasion: "/img/promo-occasion.jpg",
} as const;

function Photo({ src, alt, className = "", sizes }: { src: string; alt: string; className?: string; sizes: string }) {
  return <Image src={src} alt={alt} fill sizes={sizes} className={`object-cover object-top ${className}`} priority />;
}

const TILES: { src: string; label: string; href: string }[] = [
  { src: HERO_IMAGES.women, label: "Nữ", href: "/?audience=women#catalog" },
  { src: HERO_IMAGES.men, label: "Nam", href: "/?audience=men#catalog" },
  { src: HERO_IMAGES.kids, label: "Trẻ em", href: "/?audience=kids#catalog" },
  { src: HERO_IMAGES.accessories, label: "Phụ kiện", href: "/?category=phu-kien#catalog" },
];

export function Hero({ totalItems }: { totalItems: number }) {
  return (
    <section>
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-1 sm:gap-1.5 bg-cream">
        {/* MAIN BANNER */}
        <div className="lg:col-span-8 relative overflow-hidden min-h-[460px] lg:min-h-[540px] bg-gradient-to-br from-sand-200 via-sand-100 to-camel-100">
          {/* two catalog photos on the right, offset like an editorial spread */}
          <div className="absolute inset-y-0 right-0 w-[42%] hidden sm:block">
            <div className="absolute top-8 bottom-0 left-[4%] w-[46%] overflow-hidden rounded-t-[999px] shadow-lift">
              <Photo src={HERO_IMAGES.heroWomen} alt="Thời trang nữ" sizes="(min-width:1024px) 20vw, 30vw" />
            </div>
            <div className="absolute top-0 bottom-12 right-[2%] w-[46%] overflow-hidden rounded-b-[999px] shadow-lift">
              <Photo src={HERO_IMAGES.heroMen} alt="Thời trang nam" sizes="(min-width:1024px) 20vw, 30vw" />
            </div>
          </div>
          <div className="absolute inset-0 sm:hidden opacity-30">
            <Photo src={HERO_IMAGES.heroWomen} alt="" sizes="100vw" />
          </div>

          <div className="relative z-10 h-full flex flex-col justify-center px-7 sm:px-12 py-14 max-w-[520px] lg:max-w-[58%] xl:max-w-[540px]">
            <span className="eyebrow text-slate-600 mb-5">Mùa mới · New season</span>
            <h1 className="font-display text-[38px] sm:text-[46px] xl:text-[52px] leading-[1.08] text-balance font-medium text-slate-950">
              Phong cách vượt thời gian cho bạn rạng rỡ hơn
            </h1>
            <p className="mt-5 text-[14px] leading-relaxed text-slate-700 max-w-[400px]">
              Những món đồ thiết yếu hiện đại, dễ mặc mỗi ngày.{" "}
              {totalItems > 0 ? `${totalItems.toLocaleString("vi-VN")} mẫu` : "Hàng chục ngàn mẫu"} được gợi ý riêng cho gu của bạn.
            </p>
            <div className="mt-8">
              <Link href="/#catalog" className="btn-ink">
                Mua sắm ngay <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>
        </div>

        {/* CATEGORY TILES */}
        <div className="lg:col-span-4 grid grid-cols-2 gap-1 sm:gap-1.5">
          {TILES.map((t) => (
            <Link key={t.label} href={t.href} className="group relative block overflow-hidden min-h-[190px] lg:min-h-0 bg-slate-200">
              <Photo src={t.src} alt={t.label} className="group-hover:scale-105 transition-transform duration-700" sizes="(min-width:1024px) 16vw, 50vw" />
              <div className="absolute inset-0 scrim-bottom" />
              <div className="absolute left-4 bottom-4 text-white">
                <p className="font-display text-[22px] leading-tight">{t.label}</p>
                <p className="text-[11px] mt-1 flex items-center gap-1 opacity-90 group-hover:gap-2 transition-all">
                  Xem ngay <ArrowRight className="w-3 h-3" />
                </p>
              </div>
            </Link>
          ))}
        </div>
      </div>
    </section>
  );
}

const PERKS = [
  { icon: Truck, title: "Miễn phí vận chuyển", sub: "Cho đơn hàng từ 500.000đ" },
  { icon: RotateCcw, title: "Đổi trả dễ dàng", sub: "Đổi trả miễn phí trong 7 ngày" },
  { icon: CreditCard, title: "Thanh toán an toàn", sub: "Bảo mật khi thanh toán" },
  { icon: ShieldCheck, title: "Chất lượng tuyển chọn", sub: "Nguồn gốc sản phẩm minh bạch" },
];

export function PerkStrip() {
  return (
    <div className="bg-sand-100 border-y border-slate-200">
      <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 py-4 grid grid-cols-2 lg:grid-cols-4 gap-y-4 gap-x-6">
        {PERKS.map((p) => (
          <div key={p.title} className="flex items-center justify-center lg:justify-start gap-3">
            <p.icon className="w-6 h-6 text-slate-800 stroke-[1.3] shrink-0" />
            <div>
              <p className="text-[12px] font-semibold text-slate-900">{p.title}</p>
              <p className="text-[11px] text-slate-500">{p.sub}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
