/* SignBridge AI — Landing interactions */
(() => {
  "use strict";

  // --- Año dinámico en el footer ---
  document.getElementById("year").textContent = new Date().getFullYear();

  // --- Menú móvil ---
  const toggle = document.querySelector(".nav__toggle");
  const links = document.querySelector(".nav__links");
  toggle.addEventListener("click", () => {
    const open = links.classList.toggle("open");
    toggle.setAttribute("aria-expanded", open);
  });
  links.addEventListener("click", e => {
    if (e.target.tagName === "A") {
      links.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    }
  });

  // --- Reveal on scroll ---
  const io = new IntersectionObserver(entries => {
    entries.forEach(en => {
      if (en.isIntersecting) {
        en.target.classList.add("visible");
        io.unobserve(en.target);
      }
    });
  }, { threshold: 0.12 });
  document.querySelectorAll(".reveal").forEach(el => io.observe(el));

  // --- Link activo según sección visible ---
  const sections = document.querySelectorAll("main section[id], header[id]");
  const navAnchors = document.querySelectorAll(".nav__links a");
  const spy = new IntersectionObserver(entries => {
    entries.forEach(en => {
      if (!en.isIntersecting) return;
      navAnchors.forEach(a =>
        a.classList.toggle("active", a.getAttribute("href") === "#" + en.target.id)
      );
    });
  }, { rootMargin: "-40% 0px -55% 0px" });
  sections.forEach(s => spy.observe(s));

  // --- Newsletter (demo) ---
  const form = document.getElementById("newsletter-form");
  const msg = document.getElementById("newsletter-msg");
  form.addEventListener("submit", e => {
    e.preventDefault();
    msg.textContent = "¡Gracias! Te has suscrito al boletín de SignBridge AI.";
    form.reset();
  });

  // --- Partículas del hero (canvas ligero) ---
  const canvas = document.getElementById("particles");
  if (canvas && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const ctx = canvas.getContext("2d");
    let w, h, dots;
    const N = 55, LINK = 130;

    const resize = () => {
      w = canvas.width = canvas.offsetWidth;
      h = canvas.height = canvas.offsetHeight;
      dots = Array.from({ length: N }, () => ({
        x: Math.random() * w, y: Math.random() * h,
        vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35
      }));
    };
    resize();
    addEventListener("resize", resize);

    const draw = () => {
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < N; i++) {
        const d = dots[i];
        d.x += d.vx; d.y += d.vy;
        if (d.x < 0 || d.x > w) d.vx *= -1;
        if (d.y < 0 || d.y > h) d.vy *= -1;
        ctx.beginPath();
        ctx.arc(d.x, d.y, 1.6, 0, 7);
        ctx.fillStyle = "rgba(45,212,191,.55)";
        ctx.fill();
        for (let j = i + 1; j < N; j++) {
          const e = dots[j], dx = d.x - e.x, dy = d.y - e.y, dist = Math.hypot(dx, dy);
          if (dist < LINK) {
            ctx.beginPath();
            ctx.moveTo(d.x, d.y); ctx.lineTo(e.x, e.y);
            ctx.strokeStyle = `rgba(139,92,246,${.22 * (1 - dist / LINK)})`;
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      }
      requestAnimationFrame(draw);
    };
    draw();
  }
})();
