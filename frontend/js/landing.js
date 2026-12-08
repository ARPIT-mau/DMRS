import { api } from "./api.js";
import { clear, h, initPage, movieUrl, pct, poster } from "./ui.js";

const user = await initPage({ active: "" });
if (user) {
  clear(document.getElementById("hero-actions")).append(
    h("a", { class: "btn btn--primary", href: "/pages/recommendations.html" }, "Your recommendations"),
    h("a", { class: "btn", href: "/pages/discover.html" }, "Browse the catalogue"));
}

async function loadReadingList() {
  const list = document.getElementById("reading-list");
  try {
    const { data } = await api("/movies", { params: { group: "long_tail", sort: "rating", min_ratings: 8, per_page: 5 } });
    if (!data.length) throw new Error("No long-tail titles meet the rating threshold.");
    list.replaceChildren(...data.map((movie) => h("li", {},
      h("div", { style: "width:46px" }, poster(movie)),
      h("div", {},
        h("a", { class: "reading__title", href: movieUrl(movie) }, movie.title),
        h("div", { class: "reading__meta" }, `${movie.year} · ${movie.avg_rating.toFixed(1)} avg from ${movie.rating_count} ratings`)))));
  } catch (error) {
    list.replaceChildren(h("li", { class: "muted", style: "display:block" }, error.message));
  }
}

function delta(from, to, digits, isPercent) {
  const fmt = (v) => (isPercent ? pct(v, digits) : v.toFixed(digits));
  const change = from === 0 ? 0 : ((to - from) / from) * 100;
  return h("div", { class: "evidence__delta" }, `${fmt(from)} → `, h("strong", {}, fmt(to)),
    ` (${change >= 0 ? "+" : ""}${change.toFixed(0)}%)`);
}

async function loadEvidence() {
  const host = document.getElementById("evidence");
  try {
    const { data } = await api("/fairness/results");
    const k = data.meta.k;
    const base = data.models.find((m) => m.key === "hybrid");
    const fair = data.models.find((m) => m.key === "fair_hybrid_0.3");
    const cell = (label, from, to, digits, isPercent) => h("div", {},
      h("p", { class: "label" }, label),
      h("p", { class: "evidence__value mono" }, isPercent ? pct(to, digits) : to.toFixed(digits)),
      delta(from, to, digits, isPercent));
    host.replaceChildren(
      h("div", { class: "evidence" },
        cell("Long-tail share of lists", base.long_tail_exposure, fair.long_tail_exposure, 1, true),
        cell("Exposure Gini (lower is fairer)", base.gini, fair.gini, 3, false),
        cell("Catalogue coverage", base.catalogue_coverage, fair.catalogue_coverage, 1, true),
        cell(`NDCG@${k} (relevance)`, base[`ndcg@${k}`], fair[`ndcg@${k}`], 3, false)),
      h("p", { class: "evidence__foot" },
        `Hybrid versus fairness-aware hybrid at λ = 0.3, top-${k} lists for ${data.meta.users_evaluated} users on a 20% per-user hold-out of MovieLens 100K. Popularity is computed from training ratings only.`));
  } catch (error) {
    host.replaceChildren(h("p", { class: "muted" },
      error.status === 404 ? "Evaluation results are not available yet. Run the training script to generate them." : error.message));
  }
}

loadReadingList();
loadEvidence();
