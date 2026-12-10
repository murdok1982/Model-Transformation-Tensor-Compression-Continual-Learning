
(() => {
  const cards = [...document.querySelectorAll(".card")];
  const check = (card) => {
    const width = card.dataset.width;
    const iframe = card.querySelector("iframe");
    const verdict = document.getElementById(`v-${width}`);
    const meta = document.getElementById(`m-${width}`);
    try {
      const doc = iframe.contentDocument;
      if (!doc || !doc.documentElement) throw new Error("sin documento");
      const root = doc.documentElement;
      const body = doc.body;
      const scrollWidth = Math.max(root.scrollWidth, body ? body.scrollWidth : 0);
      const clientWidth = root.clientWidth;
      const overflow = scrollWidth - clientWidth;
      const ok = overflow <= 1;
      verdict.textContent = ok ? "sin overflow" : `overflow +${overflow}px`;
      verdict.className = `verdict ${ok ? "ok" : "bad"}`;
      meta.textContent = `scrollWidth=${scrollWidth}px · clientWidth=${clientWidth}px\nsidebar=${getComputedStyle(root).getPropertyValue("--sidebar").trim() || "auto"}`;
    } catch (error) {
      verdict.textContent = "no medible";
      verdict.className = "verdict bad";
      meta.textContent = String(error);
    }
  };
  cards.forEach((card) => {
    const iframe = card.querySelector("iframe");
    iframe.addEventListener("load", () => setTimeout(() => check(card), 900));
  });
  window.addEventListener("resize", () => cards.forEach(check));
})();
