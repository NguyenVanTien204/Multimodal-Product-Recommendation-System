import type { Config } from "tailwindcss";

/**
 * Design tokens for the "warm editorial" storefront.
 *
 * `slate` and `emerald` are deliberately re-mapped instead of renamed: every page/modal in the app already uses
 * `slate-*` for neutrals and `emerald-*` for the accent, so remapping them gives the whole app the new look at once
 * (cream/sand neutrals + camel accent). New code should prefer the semantic names `ink`, `sand`, `camel`, `sale`.
 */
const sand = {
  50: "#faf7f2",
  100: "#f4efe6",
  200: "#e9e1d4",
  300: "#d7ccba",
  400: "#a99d8b",
  500: "#7f7466",
  600: "#625849",
  700: "#4a4136",
  800: "#322c25",
  900: "#201c18",
  950: "#12100e",
};

const camel = {
  50: "#faf3e9",
  100: "#f2e4cd",
  200: "#e6cba3",
  300: "#d5ad76",
  400: "#c08e52",
  500: "#a87238",
  600: "#8e5e2c",
  700: "#724a24",
  800: "#5a3a20",
  900: "#46301d",
  950: "#2a1c10",
};

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        slate: sand,
        emerald: camel,
        teal: camel,
        sand,
        camel,
        ink: sand[950],
        cream: "#f6f1e9",
        sale: "#b3261e",
        brand: camel,
      },
      fontFamily: {
        sans: ["var(--font-sans)", "ui-sans-serif", "system-ui", "sans-serif"],
        display: ["var(--font-display)", "Georgia", "serif"],
        script: ["var(--font-script)", "cursive"],
      },
      // Sharper corners than the Tailwind defaults: the concept uses small radii on cards and buttons.
      borderRadius: {
        lg: "4px",
        xl: "6px",
        "2xl": "8px",
        "3xl": "12px",
      },
      boxShadow: {
        card: "0 1px 2px rgba(32, 28, 24, 0.05), 0 6px 18px -8px rgba(32, 28, 24, 0.12)",
        lift: "0 18px 40px -18px rgba(32, 28, 24, 0.35)",
      },
      animation: {
        "fade-in": "fadeIn 0.25s ease-out forwards",
        "slide-up": "slideUp 0.3s ease-out forwards",
        "pulse-subtle": "pulseSubtle 2s cubic-bezier(0.4, 0, 0.6, 1) infinite",
      },
      keyframes: {
        fadeIn: {
          "0%": { opacity: "0", transform: "translateY(4px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        slideUp: {
          "0%": { opacity: "0", transform: "translateY(16px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        pulseSubtle: {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.7" },
        },
      },
    },
  },
  plugins: [],
};

export default config;
