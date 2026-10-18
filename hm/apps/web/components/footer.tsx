"use client";

import React from "react";
import Link from "next/link";

const COLUMNS: { title: string; links: { label: string; href?: string }[] }[] = [
  {
    title: "Mua sắm",
    links: [
      { label: "Nữ", href: "/?audience=women#catalog" },
      { label: "Nam", href: "/?audience=men#catalog" },
      { label: "Teen", href: "/?audience=divided#catalog" },
      { label: "Trẻ em", href: "/?audience=kids#catalog" },
      { label: "Em bé", href: "/?audience=baby#catalog" },
      { label: "Bán chạy", href: "/?sort=bestseller#catalog" },
    ],
  },
  {
    title: "Tiện ích",
    links: [
      { label: "Stylist AI", href: "/assistant" },
      { label: "So sánh sản phẩm", href: "/compare" },
      { label: "Danh sách yêu thích", href: "/wishlist" },
      { label: "Đơn hàng của tôi", href: "/orders" },
      { label: "Tài khoản", href: "/account" },
    ],
  },
  {
    title: "Chăm sóc khách hàng",
    links: [
      { label: "Trung tâm trợ giúp" },
      { label: "Vận chuyển & đổi trả" },
      { label: "Hướng dẫn chọn size" },
      { label: "Tra cứu đơn hàng", href: "/orders" },
      { label: "Liên hệ" },
    ],
  },
  {
    title: "Về ShopSense",
    links: [{ label: "Câu chuyện thương hiệu" }, { label: "Bền vững & chất liệu" }, { label: "Hệ thống cửa hàng" }, { label: "Tuyển dụng" }],
  },
];

export function Footer() {
  return (
    <footer className="w-full bg-slate-950 text-slate-300 mt-16">
      <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 pt-14 pb-8">
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-[1.4fr_repeat(4,1fr)] gap-10">
          <div className="col-span-2 md:col-span-3 lg:col-span-1">
            <p className="font-display text-[26px] tracking-[0.22em] text-white font-medium">SHOPSENSE</p>
            <p className="text-[8px] tracking-[0.3em] text-slate-500 mt-1 uppercase">Phong cách của bạn</p>
            <p className="text-[13px] text-slate-400 leading-relaxed mt-5 max-w-xs">
              Thời trang hiện đại cho một ngày mai rạng rỡ hơn. Thiết kế chu đáo, tuyển chọn có trách nhiệm.
            </p>
            <p className="text-[12px] text-slate-500 mt-5">
              Hỗ trợ: <strong className="text-slate-200">1900 6868</strong> (8:00 – 21:00)
            </p>
          </div>

          {COLUMNS.map((col) => (
            <div key={col.title}>
              <h4 className="text-[11px] font-semibold tracking-[0.2em] uppercase text-white mb-4">{col.title}</h4>
              <ul className="space-y-2.5 text-[13px]">
                {col.links.map((l) => (
                  <li key={l.label}>
                    {l.href ? (
                      <Link href={l.href} className="text-slate-400 hover:text-white transition-colors">
                        {l.label}
                      </Link>
                    ) : (
                      <span className="text-slate-400">{l.label}</span>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="mt-12 pt-6 border-t border-slate-800 flex flex-col sm:flex-row items-center justify-between gap-3 text-[11px] text-slate-500">
          <span>© {new Date().getFullYear()} ShopSense. Tất cả các quyền được bảo lưu.</span>
          <div className="flex items-center gap-5">
            <span>Chính sách bảo mật</span>
            <span>Điều khoản dịch vụ</span>
            <span>Thanh toán an toàn</span>
          </div>
        </div>
      </div>
    </footer>
  );
}
