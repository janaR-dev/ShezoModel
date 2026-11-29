/** Tailwind build for the Shezo web app (output: web/tailwind.css). */
module.exports = {
  content: [require("path").join(__dirname, "index.html"), require("path").join(__dirname, "app.js")],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "Helvetica Neue",
          "Arial",
          "sans-serif",
        ],
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
      },
      colors: {
        /* White paper surfaces with a faint blue cast, like a clean printed page. */
        ink: {
          950: "#f4f6fb",
          900: "#ffffff",
          800: "#e2e8f0",
        },
        /* A real white, for surfaces that must stay white whatever the theme does. */
        paper: "#ffffff",
        /* Display ink: the navy used for headline type and logo lockups. */
        navy: {
          900: "#0f172a",
          800: "#1e293b",
          700: "#334155",
        },
        /* Signal orange: buttons, active states, the logo dot. */
        brand: {
          50: "#fff7ed",
          300: "#9a3412",
          400: "#ea580c",
          500: "#c2410c",
          600: "#7c2d12",
        },
        /* The app was built dark-first, so "white" is remapped to navy ink:
           text-white, border-white/10 and bg-white/5 become dark ink over paper,
           and every existing utility keeps its contrast relationship. */
        white: "#0f172a",
        /* Cool greys, inverted so the old light-on-dark text reads dark-on-light. */
        slate: {
          50: "#0f172a",
          100: "#1e293b",
          200: "#1e293b",
          300: "#334155",
          400: "#475569",
          500: "#64748b",
          600: "#94a3b8",
          700: "#cbd5e1",
          800: "#e2e8f0",
          900: "#f1f5f9",
        },
      },
      boxShadow: {
        panel: "0 1px 2px rgba(15, 23, 42, 0.04), 0 16px 40px -28px rgba(15, 23, 42, 0.45)",
      },
    },
  },
  plugins: [],
};
