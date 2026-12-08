import { api } from "./api.js";
import { GROUP_LABEL, clear, errorState, h, initPage, movieUrl, pct, poster, stateBlock } from "./ui.js";

const user = await initPage({ active: "fairness" });

const COLORS = { neutral: "#8f8a7e", faint: "#55524b", accent: "#d9a441", grid: "#2d2c29", text: "#a09b90",
  popular: "#55524b", medium: "#9c9484", long_tail: "#d9a441" };

if (window.Chart) {
  Chart.defaults.font.family = '"Hanken Grotesk", "Segoe UI", sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.color = COLORS.text;
  Chart.defaults.animation = false;
  Chart.defaults.borderColor = COLORS.grid;
  Chart.defaults.plugins.legend.labels.boxWidth = 10;
  Chart.defaults.plugins.legend.labels.boxHeight = 10;
}

const LOWER_IS_BETTER = new Set(["rmse", "mae", "gini"]);

// ------------------------------------------------------------------ results
async function loadReport() {
  const protocol = document.getElementById("protocol");
  try {
    const { data } = await api("/fairness/results");
    const m = data.meta;
    protocol.textContent = `All models are fitted on the training split only and scored on the same held-out ratings: a seeded ${pct(m.test_ratio)} per-user hold-out of ${m.dataset} (${m.n_train_ratings.toLocaleString()} train, ${m.n_test_ratings.toLocaleString()} test ratings). `
      + `Ranking metrics use top-${m.k} lists for the ${m.users_evaluated} users with at least one test rating of ${m.like_threshold}+ stars, ranking every film they had not rated in training. Popularity is computed from training ratings only.`;
    document.getElementById("report").hidden = false;
    document.querySelectorAll(".k").forEach((el) => { el.textContent = m.k; });
    renderImbalance(m);
    renderTable(data);
    renderCharts(data);
  } catch (error) {
    protocol.replaceChildren();
    protocol.append(error.status === 404
      ? "No evaluation results found. Run `python -m ml_engine.train` to produce them."
      : error.message);
  }
}

function renderImbalance(meta) {
  const total = Object.values(meta.group_sizes).reduce((a, b) => a + b, 0);
  const rows = ["popular", "medium", "long_tail"].map((group) => {
    const titles = meta.group_sizes[group] / total;
    const ratings = meta.group_interaction_share[group];
    const bar = (value, color) => h("div", { class: "imb-bar" },
      h("i", {}, h("b", { style: `width:${value * 100}%;background:${color}` })), h("span", {}, pct(value, 1)));
    return h("div", { class: "imb-row" },
      h("div", { class: "imb-row__name" }, GROUP_LABEL[group], h("small", {}, `${meta.group_sizes[group]} titles`)),
      h("div", { class: "imb-bars" }, bar(titles, COLORS.faint), bar(ratings, COLORS.accent)));
  });
  document.getElementById("imbalance").replaceChildren(h("div", { class: "imbalance" },
    h("div", { class: "imb-key" }, h("span", { class: "k-titles" }, "Share of titles"), h("span", { class: "k-ratings" }, "Share of training ratings")),
    ...rows));
}

function renderTable(data) {
  const k = data.meta.k;
  const columns = [
    [`precision@${k}`, `P@${k}`, 3], [`recall@${k}`, `R@${k}`, 3], [`f1@${k}`, `F1@${k}`, 3], [`ndcg@${k}`, `NDCG@${k}`, 3],
    ["rmse", "RMSE", 3], ["mae", "MAE", 3], ["intra_list_diversity", "Diversity", 3],
    ["catalogue_coverage", "Coverage", 3], ["long_tail_exposure", "Long-tail", 3], ["gini", "Gini", 3], ["avg_popularity", "Avg. ratings", 1],
  ];
  const best = {};
  for (const [key] of columns) {
    if (key === "avg_popularity") continue;
    const values = data.models.map((m) => m[key]).filter((v) => v !== null);
    best[key] = LOWER_IS_BETTER.has(key) ? Math.min(...values) : Math.max(...values);
  }
  const label = (model) => (model.key.startsWith("fair_hybrid") ? `Fairness-aware hybrid, λ = ${model.lambda}` : model.key === "hybrid" ? "Hybrid (λ = 0)" : model.label);
  const head = h("tr", {}, h("th", {}, "Model"), columns.map(([, name]) => h("th", {}, name)));
  const body = data.models.map((model) => h("tr", {}, h("td", {}, label(model)),
    columns.map(([key, , digits]) => {
      const value = model[key];
      return h("td", { class: value !== null && best[key] === value ? "best" : "" }, value === null ? "n/a" : value.toFixed(digits));
    })));
  document.getElementById("table").replaceChildren(h("table", { class: "data" }, h("thead", {}, head), h("tbody", {}, body)));
  document.getElementById("table-note").textContent =
    `Highlighted values are the best in each column. Precision, recall, F1 and NDCG at K = ${k}. Re-ranking leaves rating predictions unchanged, so RMSE and MAE are n/a for fairness-aware rows. Avg. ratings is the mean training-set popularity of recommended films.`;
}

function renderCharts(data) {
  if (!window.Chart) return;
  const k = data.meta.k;
  const sweep = data.models.filter((m) => m.key === "hybrid" || m.key.startsWith("fair_hybrid"))
    .sort((a, b) => a.lambda - b.lambda);
  const lambdas = sweep.map((m) => String(m.lambda));
  const axis = (title, extra = {}) => ({ title: { display: true, text: title }, grid: { color: COLORS.grid }, ...extra });
  const line = (label, key, color, axisId, dashed = false) => ({
    label, data: sweep.map((m) => m[key]), borderColor: color, backgroundColor: color, borderWidth: 2,
    pointRadius: 3, tension: 0, yAxisID: axisId, borderDash: dashed ? [5, 4] : [],
  });

  new Chart(document.getElementById("chart-ndcg"), {
    type: "line",
    data: { labels: lambdas, datasets: [line(`NDCG@${k}`, `ndcg@${k}`, COLORS.accent, "y")] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { x: axis("λ"), y: axis(`NDCG@${k}`, { beginAtZero: false }) } },
  });

  new Chart(document.getElementById("chart-fair"), {
    type: "line",
    data: { labels: lambdas, datasets: [
      line("Gini (lower is fairer)", "gini", COLORS.neutral, "y", true),
      line("Long-tail share", "long_tail_exposure", COLORS.accent, "y1")] },
    options: { maintainAspectRatio: false, plugins: { legend: { position: "bottom" } },
      scales: { x: axis("λ"), y: axis("Gini", { position: "left" }),
        y1: axis("Long-tail share", { position: "right", grid: { drawOnChartArea: false } }) } },
  });

  const names = data.models.map((m) => (m.key.startsWith("fair_hybrid") ? `Fair hybrid λ ${m.lambda}` : m.key === "hybrid" ? "Hybrid" : m.label));
  new Chart(document.getElementById("chart-exposure"), {
    type: "bar",
    data: { labels: names, datasets: ["popular", "medium", "long_tail"].map((group) => ({
      label: GROUP_LABEL[group], data: data.models.map((m) => m.group_exposure[group] * 100),
      backgroundColor: COLORS[group], borderWidth: 0 })) },
    options: { indexAxis: "y", maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.x.toFixed(1)}%` } } },
      scales: { x: { stacked: true, max: 100, grid: { color: COLORS.grid }, ticks: { callback: (v) => `${v}%` } },
        y: { stacked: true, grid: { display: false } } } },
  });
}

// ---------------------------------------------------------- live comparison
const LAMBDAS = [0.1, 0.2, 0.3, 0.5];
let compareLambda = 0.3;
const compareBody = document.getElementById("compare-body");

function listItem(movie, kind) {
  let move = null;
  if (kind === "fair") {
    if (movie.new_in_fair) move = h("span", { class: "cmp__move" }, `new, was #${movie.conventional_rank}`);
    else if (movie.rank_change > 0) move = h("span", { class: "cmp__move" }, `↑ ${movie.rank_change}`);
    else if (movie.rank_change < 0) move = h("span", { class: "cmp__move cmp__move--dim" }, `↓ ${-movie.rank_change}`);
  } else if (!movie.kept_in_fair) {
    move = h("span", { class: "cmp__move cmp__move--dim" }, "dropped");
  }
  return h("li", { class: kind === "conventional" && !movie.kept_in_fair ? "is-dropped" : "" },
    h("span", { class: "cmp__no" }, String(movie.rank)),
    h("div", { style: "width:36px" }, poster(movie)),
    h("div", {}, h("a", { class: "cmp__title", href: movieUrl(movie) }, movie.title),
      h("div", { class: "cmp__sub" }, `${movie.year} · ${GROUP_LABEL[movie.popularity_group]} · ${movie.rating_count} ratings`)),
    move);
}

async function loadCompare() {
  if (!user) {
    clear(compareBody).append(stateBlock("Sign in to compare",
      "The comparison uses your own ratings to build both rankings from the same hybrid scores.",
      h("a", { class: "btn btn--primary btn--small", href: `/pages/login.html?next=${encodeURIComponent("/pages/fairness.html#compare")}` }, "Sign in")));
    return;
  }
  clear(compareBody).append(h("div", { class: "skeleton", style: "height:240px" }));
  try {
    const { data } = await api("/recommendations/compare", { params: { k: 10, lambda: compareLambda } });
    const stat = (s) => `${pct(s.long_tail_share)} long-tail · average film has ${s.avg_interactions.toFixed(0)} ratings`;
    clear(compareBody);
    if (data.mode !== "personalised") {
      compareBody.append(h("p", { class: "muted", style: "margin-bottom:24px;max-width:62ch" },
        "You have not rated any films yet, so both lists fall back to genres or overall popularity. Rate a few films for a meaningful comparison."));
    }
    compareBody.append(h("div", { class: "cmp" },
      h("div", { class: "cmp__col" }, h("h3", {}, "Conventional (λ = 0)"), h("p", { class: "cmp__stat" }, stat(data.summary.conventional)),
        h("ol", { class: "cmp__list" }, data.conventional.map((m) => listItem(m, "conventional")))),
      h("div", { class: "cmp__col cmp__col--fair" }, h("h3", {}, `Fairness-aware (λ = ${data.lambda})`), h("p", { class: "cmp__stat" }, stat(data.summary.fair)),
        h("ol", { class: "cmp__list" }, data.fair.map((m) => listItem(m, "fair"))))),
      h("p", { class: "faint", style: "margin-top:20px;font-size:0.82rem" },
        `${data.summary.overlap} of ${data.k} films appear in both lists. Fair score = normalised hybrid score − λ × normalised popularity, applied to the top candidates only.`));
  } catch (error) { clear(compareBody).append(errorState(error, loadCompare)); }
}

const seg = document.getElementById("lambda-seg");
seg.replaceChildren(...LAMBDAS.map((value) => h("button", {
  type: "button", "data-v": value, "aria-pressed": String(value === compareLambda),
  onClick: () => { compareLambda = value; [...seg.children].forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.v) === value))); loadCompare(); },
}, String(value))));
if (!user) seg.hidden = true;

loadReport();
loadCompare();
