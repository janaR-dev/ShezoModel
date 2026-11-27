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
        // Warm graphite surfaces instead of the old blue-slate.
        ink: {
          950: "#121016",
          900: "#1a1720",
          800: "#2d2837",
        },
        // Muted periwinkle: calm on the dark base, never neon.
        brand: {
          300: "#c9cff6",
          400: "#a9b4ee",
          500: "#8f9de6",
        },
        // Warm greys, so the existing text classes follow the new theme.
        slate: {
          50: "#fafaf9",
          100: "#f5f5f4",
          200: "#e7e5e4",
          300: "#d6d3d1",
          400: "#a8a29e",
          500: "#78716c",
          600: "#57534e",
          700: "#44403c",
          800: "#292524",
          900: "#1c1917",
        },
      },
      boxShadow: {
        panel: "0 1px 2px rgba(0, 0, 0, 0.45)",
      },
    },
  },
  plugins: [],
};
