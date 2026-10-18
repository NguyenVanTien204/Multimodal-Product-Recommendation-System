import type { Metadata } from "next";
import { Inter, Playfair_Display, Dancing_Script } from "next/font/google";
import "./globals.css";
import { AppProvider } from "@/lib/context";
import { WishlistProvider } from "@/lib/wishlist";
import { LayoutWrapper } from "@/components/layout-wrapper";

const sans = Inter({ subsets: ["latin", "vietnamese"], variable: "--font-sans", display: "swap" });
const display = Playfair_Display({
  subsets: ["latin", "vietnamese"],
  variable: "--font-display",
  display: "swap",
});
const script = Dancing_Script({ subsets: ["latin", "vietnamese"], variable: "--font-script", display: "swap" });

export const metadata: Metadata = {
  title: "ShopSense — Thời Trang Cá Nhân Hóa",
  description:
    "ShopSense: Khám phá hàng chục ngàn mẫu thời trang đa phong cách cùng trải nghiệm mua sắm thông minh, gợi ý chuẩn gu và dịch vụ tận tâm.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="vi" className={`light ${sans.variable} ${display.variable} ${script.variable}`}>
      <body className="bg-cream text-slate-900 antialiased selection:bg-slate-900 selection:text-white min-h-screen flex flex-col font-sans">
        <AppProvider>
          <WishlistProvider>
            <LayoutWrapper>{children}</LayoutWrapper>
          </WishlistProvider>
        </AppProvider>
      </body>
    </html>
  );
}
