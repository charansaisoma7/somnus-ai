import type { Config } from "tailwindcss";
import animate from "tailwindcss-animate";

const rgb = (v: string) => `rgb(var(--${v}) / <alpha-value>)`;

const config: Config = {
  darkMode: "class",
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    container: { center: true, padding: "1.5rem", screens: { "2xl": "1200px" } },
    extend: {
      colors: {
        bg: rgb("bg"),
        ink: { DEFAULT: rgb("ink"), muted: rgb("ink-muted") },
        line: rgb("line"),
        accent: { DEFAULT: rgb("accent"), ink: rgb("accent-ink") },
        danger: rgb("danger"),
        stage: {
          wake: rgb("stage-wake"),
          n1: rgb("stage-n1"),
          n2: rgb("stage-n2"),
          n3: rgb("stage-n3"),
          rem: rgb("stage-rem"),
        },
      },
      fontFamily: {
        display: ["var(--font-display)", "Georgia", "serif"],
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
      },
      fontSize: {
        // major third on a 16 px base
        xs: ["0.75rem", { lineHeight: "1rem" }],
        sm: ["0.875rem", { lineHeight: "1.375rem" }],
        base: ["1rem", { lineHeight: "1.6" }],
        lg: ["1.25rem", { lineHeight: "1.75rem" }],
        xl: ["1.5625rem", { lineHeight: "2rem" }],
        "2xl": ["1.953rem", { lineHeight: "2.4rem" }],
        "3xl": ["2.441rem", { lineHeight: "2.8rem" }],
        "4xl": ["3.052rem", { lineHeight: "1.1" }],
      },
      borderRadius: { panel: "1.25rem", control: "0.75rem" },
      maxWidth: { prose: "68ch" },
    },
  },
  plugins: [animate],
};

export default config;
