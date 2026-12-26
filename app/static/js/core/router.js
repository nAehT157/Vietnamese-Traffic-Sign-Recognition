/**
 * Hash router for the three VN-TSR pages.
 *   #detect     · Nhận diện biển báo (default)
 *   #pipeline   · Phân tích xử lý ảnh
 *   #webcam · Webcam
 */

export const ROUTES = ["detect", "pipeline", "webcam"];

export const ROUTE_META = {
  detect: {
    title: "Nhận diện biển báo",
    documentTitle: "Nhận diện biển báo · VN-TSR",
  },
  pipeline: {
    title: "Phân tích xử lý ảnh",
    documentTitle: "Phân tích xử lý ảnh · VN-TSR",
  },
  webcam: {
    title: "Webcam",
    documentTitle: "Webcam · VN-TSR",
  },
};

export function currentRoute() {
  const hash = window.location.hash.replace(/^#/, "").trim();
  return ROUTES.includes(hash) ? hash : "detect";
}

export function navigate(route) {
  const target = ROUTES.includes(route) ? route : "detect";
  if (window.location.hash === `#${target}`) return;
  window.location.hash = `#${target}`;
}

function applyRoute(route) {
  document.querySelectorAll(".nav-link[data-route]").forEach((link) => {
    const active = link.dataset.route === route;
    link.classList.toggle("is-active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });

  const activeLink = document.querySelector(".nav-link.is-active");
  if (activeLink) {
    const nav = activeLink.parentElement;
    if (nav && nav.scrollWidth > nav.clientWidth) {
      activeLink.scrollIntoView({ block: "nearest", inline: "center", behavior: "smooth" });
    }
  }

  document.querySelectorAll("[data-page]").forEach((page) => {
    page.hidden = page.dataset.page !== route;
  });

  const meta = ROUTE_META[route];
  if (meta) document.title = meta.documentTitle;
}

export function initRouter({ onChange } = {}) {
  const handleRoute = ({ scroll = true } = {}) => {
    if (location.hash === "#experiment") history.replaceState(null, "", "#webcam");
    const route = currentRoute();

    if (!window.location.hash || !ROUTES.includes(window.location.hash.replace(/^#/, ""))) {
      window.history.replaceState(null, "", "#detect");
    }

    applyRoute(route);
    onChange?.(route);

    if (scroll) {
      window.scrollTo({ top: 0, left: 0, behavior: "auto" });
    }
  };

  window.addEventListener("hashchange", () => handleRoute());
  handleRoute({ scroll: false });

  return {
    currentRoute,
    navigate,
    refresh: () => handleRoute({ scroll: false }),
  };
}
