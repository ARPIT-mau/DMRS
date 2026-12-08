import { api } from "./api.js";
import { h, initPage, movieUrl, poster, queryParams } from "./ui.js";

await initPage({ auth: "guest", active: document.getElementById("auth-form").dataset.mode });

const form = document.getElementById("auth-form");
const errorLine = document.getElementById("form-error");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorLine.textContent = "";
  const data = Object.fromEntries(new FormData(form));
  const missing = Object.entries(data).find(([, value]) => !String(value).trim());
  if (missing) { errorLine.textContent = "Please fill in every field."; return; }

  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  try {
    await api(`/auth/${form.dataset.mode}`, { method: "POST", body: data });
    const next = queryParams().next;
    window.location.href = next && next.startsWith("/") && !next.startsWith("//") ? next : "/pages/dashboard.html";
  } catch (error) {
    errorLine.textContent = error.message;
    button.disabled = false;
  }
});

// Aside: one real long-tail pick from the catalogue.
(async () => {
  try {
    const { data } = await api("/movies", { params: { group: "long_tail", sort: "rating", min_ratings: 8, per_page: 1 } });
    const [movie] = data;
    if (!movie) return;
    document.getElementById("aside").append(
      poster(movie, { link: false }),
      h("div", { class: "auth__pick" },
        h("p", { class: "label" }, "Long-tail pick"),
        h("h2", {}, h("a", { href: movieUrl(movie), style: "text-decoration:none" }, movie.title)),
        h("p", {}, `${movie.year} · ${movie.avg_rating.toFixed(1)} average from only ${movie.rating_count} ratings.`)));
  } catch { /* the aside is decorative; the form works without it */ }
})();
