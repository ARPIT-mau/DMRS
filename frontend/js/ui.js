import { api, catalogueMeta, currentUser } from "./api.js";

/** Minimal DOM builder. Text is always inserted as text nodes, never as HTML. */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2).toLowerCase(), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.append(child.nodeType ? child : document.createTextNode(child));
  }
  return el;
}

export const GROUP_LABEL = { popular: "Popular", medium: "Mid-list", long_tail: "Long tail" };
export const pct = (value, digits = 0) => `${(value * 100).toFixed(digits)}%`;
export const clear = (el) => { el.replaceChildren(); return el; };
export const movieUrl = (movie) => `/pages/movie.html?id=${movie.id}`;

// ---------------------------------------------------------------- page shell
export async function initPage({ auth = "optional", active = "" } = {}) {
  let user = null;
  try {
    user = await currentUser();
  } catch { /* header falls back to signed-out links; page handles its own errors */ }

  if (auth === "required" && !user) {
    const next = encodeURIComponent(window.location.pathname + window.location.search);
    window.location.replace(`/pages/login.html?next=${next}`);
    return new Promise(() => {});
  }
  if (auth === "guest" && user) {
    window.location.replace("/pages/dashboard.html");
    return new Promise(() => {});
  }
  renderHeader(user, active);
  renderFooter();
  return user;
}

function renderHeader(user, active) {
  const host = document.getElementById("site-header");
  if (!host) return;
  const link = (key, href, label) => h("a", { href, "aria-current": active === key ? "page" : null }, label);
  const links = [link("discover", "/pages/discover.html", "Discover")];
  if (user) links.push(link("recommendations", "/pages/recommendations.html", "For you"));
  links.push(link("fairness", "/pages/fairness.html", "Fairness"));

  const account = user
    ? h("div", { class: "nav__user" },
        link("dashboard", "/pages/dashboard.html", user.username),
        h("button", { class: "link-button", onClick: signOut }, "Sign out"))
    : h("div", { class: "nav__user" },
        link("login", "/pages/login.html", "Sign in"),
        h("a", { class: "btn btn--small", href: "/pages/register.html" }, "Join"));

  host.className = "site-header";
  host.replaceChildren(h("div", { class: "wrap site-header__inner" },
    h("a", { class: "wordmark", href: "/" }, "Fair", h("span", {}, "Flix")),
    h("nav", { class: "nav", "aria-label": "Primary" }, links, account)));
}

function renderFooter() {
  const host = document.getElementById("site-footer");
  if (!host) return;
  host.className = "site-footer";
  host.replaceChildren(h("div", { class: "wrap" },
    h("span", {}, "FairFlix. Fairness-aware hybrid recommendations."),
    h("span", {}, "Data: MovieLens 100K, GroupLens Research.")));
}

async function signOut() {
  try { await api("/auth/logout", { method: "POST" }); } finally { window.location.href = "/"; }
}

// -------------------------------------------------------------- feedback UI
let toastTimer;
export function toast(message, isError = false) {
  document.querySelector(".toast")?.remove();
  const el = h("div", { class: `toast${isError ? " toast--error" : ""}`, role: "status" }, message);
  document.body.append(el);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.remove(), 3200);
}

export function stateBlock(title, text, action) {
  return h("div", { class: "state" }, h("h3", {}, title), text && h("p", {}, text), action);
}

export function errorState(error, retry) {
  return stateBlock("That didn't load", error.message || "Something went wrong.",
    retry && h("button", { class: "btn btn--small", onClick: retry }, "Try again"));
}

export function skeletonPosters(count, className = "") {
  return Array.from({ length: count }, () =>
    h("div", { class: className }, h("div", { class: "skeleton", style: "aspect-ratio:2/3" }),
      h("div", { class: "skeleton", style: "height:12px;margin-top:10px;width:70%" })));
}

// ------------------------------------------------------------------ posters
const TONES = ["#3a2321", "#1f2d27", "#212835", "#352b1f", "#2b2e33", "#2d2e1e", "#40291b", "#1e2d30"];
const GENRE_ORDER = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama",
  "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western", "unknown"];

function toneFor(movie) {
  const index = Math.max(0, GENRE_ORDER.indexOf(movie.genres?.[0]));
  return TONES[(index + movie.id) % TONES.length];
}

const posterQueue = [];
let posterActive = 0;
let observer;

function pumpPosterQueue() {
  while (posterActive < 4 && posterQueue.length) {
    const { movie, node } = posterQueue.shift();
    posterActive += 1;
    api(`/movies/${movie.id}/poster`)
      .then(({ data }) => {
        if (!data.url) return;
        const img = h("img", { alt: "", loading: "lazy", decoding: "async" });
        img.addEventListener("load", () => img.classList.add("is-loaded"));
        img.src = data.url;
        node.append(img);
      })
      .catch(() => {})
      .finally(() => { posterActive -= 1; pumpPosterQueue(); });
  }
}

function watchPoster(movie, node) {
  observer ||= new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      posterQueue.push({ movie: entry.target.__movie, node: entry.target });
    }
    pumpPosterQueue();
  }, { rootMargin: "200px" });
  node.__movie = movie;
  observer.observe(node);
}

/** Poster tile: real artwork when the backend has a TMDB key, otherwise a typographic card. */
export function poster(movie, { link = true } = {}) {
  const card = h("span", { class: "poster__card" },
    h("span", { class: "poster__title" }, movie.title),
    h("span", { class: "poster__year" }, String(movie.year)));
  const node = h(link ? "a" : "div", {
    class: "poster", style: `--tone:${toneFor(movie)}`,
    href: link ? movieUrl(movie) : null,
    "aria-label": link ? `${movie.title} (${movie.year})` : null,
  }, card);
  catalogueMeta().then((meta) => { if (meta.posters_enabled) watchPoster(movie, node); }).catch(() => {});
  return node;
}

export function caption(movie) {
  const rating = movie.avg_rating ? `${movie.avg_rating.toFixed(1)} avg` : "unrated";
  return h("div", { class: "caption" },
    h("a", { href: movieUrl(movie) }, movie.title),
    h("div", { class: "caption__meta" }, `${movie.year} · ${rating}`));
}

export function posterTile(movie) {
  return h("div", { class: "tile" }, poster(movie), caption(movie));
}

// ----------------------------------------------------- rating and watchlist
export function rateControl(movie, user, onChange) {
  const wrap = h("div", { class: "rate", role: "group", "aria-label": `Rate ${movie.title}` });
  const paint = () => {
    for (const button of wrap.children) {
      const value = Number(button.dataset.value);
      button.classList.toggle("is-on", movie.user_rating >= value);
      button.classList.toggle("is-current", movie.user_rating === value);
      button.setAttribute("aria-pressed", String(movie.user_rating === value));
    }
  };
  for (let value = 1; value <= 5; value += 1) {
    wrap.append(h("button", {
      type: "button", dataset: undefined, "data-value": value, "aria-label": `${value} out of 5`,
      onClick: async () => {
        if (!user) { window.location.href = `/pages/login.html?next=${encodeURIComponent(location.pathname + location.search)}`; return; }
        const clearing = movie.user_rating === value;
        try {
          await api(`/me/ratings/${movie.id}`, clearing ? { method: "DELETE" } : { method: "PUT", body: { rating: value } });
          movie.user_rating = clearing ? null : value;
          paint();
          onChange?.(movie);
        } catch (error) { toast(error.message, true); }
      },
    }, String(value)));
  }
  paint();
  return wrap;
}

export function watchlistToggle(movie, user, onChange) {
  const button = h("button", { type: "button", class: "watch-toggle" });
  const paint = () => {
    button.textContent = movie.in_watchlist ? "On watchlist" : "+ Watchlist";
    button.setAttribute("aria-pressed", String(Boolean(movie.in_watchlist)));
  };
  button.addEventListener("click", async () => {
    if (!user) { window.location.href = `/pages/login.html?next=${encodeURIComponent(location.pathname + location.search)}`; return; }
    try {
      await api(`/me/watchlist/${movie.id}`, { method: movie.in_watchlist ? "DELETE" : "PUT" });
      movie.in_watchlist = !movie.in_watchlist;
      paint();
      onChange?.(movie);
    } catch (error) { toast(error.message, true); }
  });
  paint();
  return button;
}

export function queryParams() {
  return Object.fromEntries(new URLSearchParams(window.location.search));
}
