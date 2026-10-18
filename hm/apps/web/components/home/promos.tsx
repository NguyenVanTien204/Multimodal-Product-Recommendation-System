"use client";

import React, { useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { ArrowRight, Mail, Sparkles } from "lucide-react";
import { useToast } from "@/lib/context";
import { HERO_IMAGES } from "./hero";

function Tile({ src, label, caption, href }: { src: string; label: string; caption: string; href: string }) {
  return (
    <Link href={href} className="group relative block overflow-hidden min-h-[240px] bg-slate-200">
      <Image
        src={src}
        alt={label}
        fill
        sizes="(min-width:1024px) 20vw, 50vw"
        className="object-cover object-top group-hover:scale-105 transition-transform duration-700"
      />
      <div className="absolute inset-0 scrim-bottom" />
      <div className="absolute left-4 bottom-4 right-4 text-white">
        <p className="font-display text-[20px] leading-tight">{label}</p>
        <p className="text-[11px] opacity-90 mt-0.5">{caption}</p>
      </div>
    </Link>
  );
}

export function PromoRow() {
  return (
    <section className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 pt-12">
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-[1.25fr_0.8fr_0.8fr_1.1fr] gap-1.5 rounded-xl overflow-hidden">
        {/* collection */}
        <div className="bg-sand-200 p-8 sm:p-10 flex flex-col justify-center min-h-[240px]">
          <span className="eyebrow text-slate-600">Mùa mới bắt đầu</span>
          <h3 className="font-display text-[32px] sm:text-[38px] leading-[1.05] font-medium text-slate-950 mt-4">Bộ sưu tập mùa mới</h3>
          <p className="text-[13px] text-slate-700 mt-3 max-w-[320px] leading-relaxed">
            Chất liệu giàu texture, thiết kế tinh gọn — mỗi món đồ đều có câu chuyện riêng.
          </p>
          <Link href="/?sort=bestseller#catalog" className="btn-ink self-start mt-6 !py-3">
            Khám phá <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

        <Tile src={HERO_IMAGES.kids} label="Trẻ em" caption="Nhẹ nhàng, thoải mái" href="/?audience=kids#catalog" />
        <Tile src={HERO_IMAGES.occasion} label="Mặc đẹp mọi dịp" caption="Gợi ý phối đồ từ Stylist AI" href="/assistant" />

        {/* AI stylist */}
        <div className="relative bg-slate-950 text-white p-8 sm:p-10 flex flex-col justify-center min-h-[240px] overflow-hidden">
          <div className="absolute -right-10 -top-10 w-48 h-48 rounded-full bg-camel-700/30 blur-2xl" />
          <span className="eyebrow text-camel-300 flex items-center gap-2 relative">
            <Sparkles className="w-3.5 h-3.5" /> Stylist AI
          </span>
          <h3 className="font-display text-[30px] sm:text-[34px] leading-[1.05] font-medium mt-4 relative">
            Hỏi stylist,
            <br />
            tìm đúng món đồ
          </h3>
          <p className="text-[12px] text-white/70 mt-3 relative max-w-[300px]">
            Mô tả dịp mặc hoặc tải ảnh mẫu bạn thích — nhận gợi ý phối đồ kèm lý do.
          </p>
          <Link href="/assistant" className="btn-ghost self-start mt-6 !py-3 relative">
            Trò chuyện ngay <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </div>
    </section>
  );
}

export function Newsletter() {
  const [email, setEmail] = useState("");
  const { showToast } = useToast();

  // UI-only for now: there is no newsletter endpoint on the backend.
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!email.trim()) return;
    showToast("Cảm ơn bạn! Chúng tôi sẽ gửi ưu đãi mới nhất qua email.", "success");
    setEmail("");
  };

  return (
    <section className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 pt-12">
      <div className="bg-white rounded-xl shadow-card px-6 sm:px-10 py-8 flex flex-col lg:flex-row items-center gap-6 lg:gap-12">
        <div className="lg:w-[34%] text-center lg:text-left">
          <h3 className="font-display text-[26px] font-medium text-slate-950">Tham gia cộng đồng ShopSense</h3>
          <p className="text-[13px] text-slate-600 mt-1.5">Là người đầu tiên biết về hàng mới, ưu đãi và cảm hứng phong cách.</p>
        </div>
        <form onSubmit={submit} className="flex w-full lg:flex-1 max-w-xl">
          <div className="relative flex-1">
            <Mail className="w-4 h-4 text-slate-400 absolute left-4 top-1/2 -translate-y-1/2" />
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="Nhập địa chỉ email của bạn"
              className="w-full h-12 pl-11 pr-4 border border-slate-300 border-r-0 rounded-l-[3px] text-[13px] focus:outline-none focus:border-slate-900"
            />
          </div>
          <button type="submit" className="h-12 px-7 bg-slate-950 hover:bg-camel-800 text-white text-[12px] font-semibold tracking-[0.1em] uppercase rounded-r-[3px] transition-colors">
            Đăng ký
          </button>
        </form>
      </div>
    </section>
  );
}
