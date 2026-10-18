"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Heart,
  LogOut,
  Menu,
  Package,
  Scale,
  Search,
  ShieldCheck,
  ShoppingBag,
  Sparkles,
  User as UserIcon,
  X,
} from "lucide-react";
import { useAuth, useCart, useCompare } from "@/lib/context";
import { useWishlist } from "@/lib/wishlist";

/** Category entries: they land on the home catalog pre-filtered by audience / sort. */
const SHOP_LINKS = [
  { href: "/?audience=women#catalog", label: "Nữ" },
  { href: "/?audience=men#catalog", label: "Nam" },
  { href: "/?audience=divided#catalog", label: "Teen" },
  { href: "/?audience=kids#catalog", label: "Trẻ em" },
  { href: "/?sort=bestseller#catalog", label: "Bán chạy" },
];

export function Navbar({ onOpenAuth }: { onOpenAuth: () => void }) {
  const pathname = usePathname();
  const router = useRouter();
  const { user, logout } = useAuth();
  const { itemCount, setIsDrawerOpen } = useCart();
  const { compareItems } = useCompare();
  const { count: wishlistCount } = useWishlist();

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [accountOpen, setAccountOpen] = useState(false);
  const [query, setQuery] = useState("");
  const accountRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (accountRef.current && !accountRef.current.contains(e.target as Node)) setAccountOpen(false);
    };
    document.addEventListener("mousedown", onClick);
    return () => document.removeEventListener("mousedown", onClick);
  }, []);

  const submitSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const q = query.trim();
    setMobileMenuOpen(false);
    router.push(q ? `/?q=${encodeURIComponent(q)}#catalog` : "/#catalog");
  };

  const toolLinks = [
    { href: "/compare", label: "So sánh", icon: Scale, badge: compareItems.length },
    { href: "/assistant", label: "Stylist AI", icon: Sparkles, isHighlight: true },
  ];
  if (user?.is_admin) toolLinks.push({ href: "/admin", label: "Quản trị", icon: ShieldCheck, badge: 0 } as any);

  const iconBtn =
    "relative flex flex-col items-center gap-0.5 px-2 py-1 text-slate-800 hover:text-camel-700 transition-colors";

  return (
    <header className="sticky top-0 z-40 w-full bg-white/95 backdrop-blur-md border-b border-slate-200">
      <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:px-8 h-[68px] flex items-center gap-6 lg:gap-10">
        {/* MOBILE MENU TOGGLE */}
        <button
          onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          className="lg:hidden -ml-1 p-2 text-slate-800"
          aria-label="Mở menu"
        >
          {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>

        {/* LOGO */}
        <Link href="/" className="flex flex-col items-start leading-none group shrink-0">
          <span className="font-display text-[26px] font-medium tracking-[0.22em] text-slate-950">SHOPSENSE</span>
          <span className="text-[8px] tracking-[0.3em] text-slate-500 mt-1 uppercase">Phong cách của bạn</span>
        </Link>

        {/* PRIMARY NAV */}
        <nav className="hidden lg:flex items-center gap-7 text-[13px] font-medium text-slate-800">
          {SHOP_LINKS.map((l) => (
            <Link
              key={l.label}
              href={l.href}
              className={`relative py-1 hover:text-camel-700 transition-colors ${
                l.label === "Bán chạy" ? "text-sale" : ""
              }`}
            >
              {l.label}
            </Link>
          ))}
          <span className="h-4 w-px bg-slate-300" />
          {toolLinks.map((l) => {
            const active = pathname === l.href;
            return (
              <Link
                key={l.href}
                href={l.href}
                className={`flex items-center gap-1.5 py-1 hover:text-camel-700 transition-colors ${
                  active ? "text-slate-950 font-semibold" : l.isHighlight ? "text-camel-700" : ""
                }`}
              >
                <l.icon className="w-3.5 h-3.5" />
                {l.label}
                {l.badge ? (
                  <span className="ml-0.5 min-w-[18px] h-[18px] px-1 rounded-full bg-slate-950 text-white text-[10px] font-semibold flex items-center justify-center">
                    {l.badge}
                  </span>
                ) : null}
              </Link>
            );
          })}
        </nav>

        {/* SEARCH */}
        <form onSubmit={submitSearch} className="hidden md:flex flex-1 max-w-md ml-auto relative">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Tìm trang phục, giày dép, phụ kiện..."
            className="w-full h-10 rounded-full bg-slate-100 border border-transparent focus:border-slate-300 focus:bg-white pl-5 pr-11 text-[13px] placeholder-slate-500 focus:outline-none transition-colors"
          />
          <button type="submit" aria-label="Tìm kiếm" className="absolute right-0 top-0 h-10 w-11 flex items-center justify-center text-slate-700">
            <Search className="w-4 h-4" />
          </button>
        </form>

        {/* RIGHT ACTIONS */}
        <div className="flex items-center gap-1 sm:gap-3 ml-auto md:ml-0 text-[11px]">
          <Link href="/wishlist" className={`${iconBtn} hidden sm:flex`} aria-label="Yêu thích">
            <Heart className="w-[19px] h-[19px]" />
            <span className="hidden xl:block">Yêu thích</span>
            {wishlistCount > 0 && (
              <span className="absolute top-0 right-0.5 min-w-[16px] h-4 px-1 rounded-full bg-camel-600 text-white text-[10px] font-semibold flex items-center justify-center">
                {wishlistCount}
              </span>
            )}
          </Link>

          {/* ACCOUNT */}
          {user ? (
            <div ref={accountRef} className="relative">
              <button onClick={() => setAccountOpen((v) => !v)} className={iconBtn} aria-label="Tài khoản">
                <UserIcon className="w-[19px] h-[19px]" />
                <span className="hidden xl:block max-w-[90px] truncate">{user.full_name}</span>
              </button>
              {accountOpen && (
                <div className="absolute right-0 top-full mt-2 w-52 bg-white border border-slate-200 rounded-xl shadow-lift py-1.5 text-[13px] animate-fade-in">
                  <div className="px-4 py-2 border-b border-slate-100">
                    <p className="font-semibold text-slate-900 truncate">{user.full_name}</p>
                    <p className="text-[11px] text-camel-700">{user.is_admin ? "Quản trị viên" : "Thành viên"}</p>
                  </div>
                  <Link href="/account" onClick={() => setAccountOpen(false)} className="flex items-center gap-2.5 px-4 py-2 hover:bg-slate-50">
                    <UserIcon className="w-4 h-4 text-slate-500" /> Tài khoản của tôi
                  </Link>
                  <Link href="/orders" onClick={() => setAccountOpen(false)} className="flex items-center gap-2.5 px-4 py-2 hover:bg-slate-50">
                    <Package className="w-4 h-4 text-slate-500" /> Đơn hàng
                  </Link>
                  <button
                    onClick={() => {
                      setAccountOpen(false);
                      logout();
                    }}
                    className="w-full flex items-center gap-2.5 px-4 py-2 hover:bg-slate-50 text-sale"
                  >
                    <LogOut className="w-4 h-4" /> Đăng xuất
                  </button>
                </div>
              )}
            </div>
          ) : (
            <button onClick={onOpenAuth} className={iconBtn} aria-label="Đăng nhập">
              <UserIcon className="w-[19px] h-[19px]" />
              <span className="hidden xl:block">Đăng nhập</span>
            </button>
          )}

          {/* CART */}
          <button onClick={() => setIsDrawerOpen(true)} className={iconBtn} aria-label="Xem giỏ hàng">
            <ShoppingBag className="w-[19px] h-[19px]" />
            <span className="hidden xl:block">Giỏ hàng ({itemCount})</span>
            {itemCount > 0 && (
              <span className="xl:hidden absolute top-0 right-0.5 min-w-[16px] h-4 px-1 rounded-full bg-slate-950 text-white text-[10px] font-semibold flex items-center justify-center">
                {itemCount}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* MOBILE MENU */}
      {mobileMenuOpen && (
        <div className="lg:hidden bg-white border-t border-slate-200 px-4 pt-3 pb-5 shadow-lg">
          <form onSubmit={submitSearch} className="relative mb-3 md:hidden">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm trang phục, giày dép..."
              className="w-full h-10 rounded-full bg-slate-100 pl-5 pr-11 text-sm focus:outline-none"
            />
            <button type="submit" className="absolute right-0 top-0 h-10 w-11 flex items-center justify-center text-slate-700" aria-label="Tìm kiếm">
              <Search className="w-4 h-4" />
            </button>
          </form>
          <div className="grid grid-cols-2 gap-x-4">
            {[...SHOP_LINKS, { href: "/wishlist", label: `Yêu thích (${wishlistCount})` }, { href: "/orders", label: "Đơn hàng" }].map((l) => (
              <Link
                key={l.label}
                href={l.href}
                onClick={() => setMobileMenuOpen(false)}
                className="py-2.5 text-sm font-medium text-slate-800 border-b border-slate-100"
              >
                {l.label}
              </Link>
            ))}
            {toolLinks.map((l) => (
              <Link
                key={l.href}
                href={l.href}
                onClick={() => setMobileMenuOpen(false)}
                className="py-2.5 text-sm font-medium text-camel-700 border-b border-slate-100 flex items-center gap-2"
              >
                <l.icon className="w-4 h-4" /> {l.label}
                {l.badge ? <span className="text-xs">({l.badge})</span> : null}
              </Link>
            ))}
          </div>
        </div>
      )}
    </header>
  );
}
