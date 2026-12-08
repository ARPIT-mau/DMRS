import { api, catalogueMeta } from "./api.js";
import { GROUP_LABEL, clear, errorState, h, initPage, movieUrl, poster, rateControl, stateBlock, toast, watchlistToggle } from "./ui.js";

const user = await initPage({ auth: "required", active: "dashboard" });
document.getElementById("username").textContent = user.username;

function ledgerRow(movie, { withRating }) {
  return h("li", {},
    h("div", { style: "width:40px" }, poster(movie)),
    h("div", {},
      h("a", { class: "ledger__title", href: movieUrl(movie) }, movie.title),
      h("div", { class: "ledger__meta" }, `${movie.year} · ${movie.genres.join(", ")}`)),
    withRating ? rateControl(movie, user, refreshSummary) : watchlistToggle(movie, user, loadWatchlist));
}

async function loadRated() {
  const host = clear(document.getElementById("rated"));
  try {
    const { data } = await api("/me/ratings", { params: { limit: 12 } });
    if (!data.length) {
      host.append(stateBlock("Nothing rated yet",
        "Your recommendations get sharper with every rating. Start with a few films you know well.",
        h("a", { class: "btn btn--primary btn--small", href: "/pages/discover.html" }, "Discover films")));
      return;
    }
    host.append(h("ul", { class: "ledger" }, data.map((movie) => ledgerRow(movie, { withRating: true }))));
  } catch (error) { host.append(errorState(error, loadRated)); }
}

async function loadWatchlist() {
  const host = clear(document.getElementById("watchlist"));
  try {
    const { data } = await api("/me/watchlist");
    if (!data.length) {
      host.append(stateBlock("Your watchlist is empty", "Add films from any film page to keep them here."));
      return;
    }
    host.append(h("ul", { class: "ledger watch" }, data.map((movie) => ledgerRow(movie, { withRating: false }))));
    refreshSummary();
  } catch (error) { host.append(errorState(error, loadWatchlist)); }
}

async function refreshSummary() {
  try {
    const { data } = await api("/me/summary");
    renderFigures(data);
    renderTaste(data);
  } catch (error) { clear(document.getElementById("taste")).append(errorState(error, refreshSummary)); }
}

function renderFigures(summary) {
  const figure = (label, value) => h("div", {}, h("dt", {}, label), h("dd", { class: "mono" }, String(value)));
  document.getElementById("figures").replaceChildren(
    figure("Rated", summary.rating_count),
    figure("Watchlist", summary.watchlist_count),
    figure("Mean rating", summary.avg_rating ?? "–"));
}

function renderTaste(summary) {
  const host = clear(document.getElementById("taste"));
  if (!summary.rating_count) {
    host.append(stateBlock("No taste profile yet", "Rate a few films and your genre profile will appear here."));
    return;
  }
  const max = Math.max(...summary.genre_profile.map((g) => g.count));
  host.append(h("div", { class: "bars" }, summary.genre_profile.map((g) => h("div", { class: "bar" },
    h("span", {}, g.genre),
    h("div", { class: "bar__track" }, h("div", { class: "bar__fill", style: `width:${(g.count / max) * 100}%` })),
    h("span", { class: "bar__value" }, `${g.count} · ${g.avg_rating.toFixed(1)} avg`)))));

  const mix = summary.popularity_mix;
  const total = Object.values(mix).reduce((a, b) => a + b, 0);
  host.append(h("div", { class: "mix" },
    h("p", { class: "label" }, "How mainstream your ratings are"),
    h("div", { class: "mix__track" }, Object.entries(mix).filter(([, n]) => n).map(([group, n]) =>
      h("span", { class: `dot-${group}`, style: `width:${(n / total) * 100}%`, title: `${GROUP_LABEL[group]}: ${n}` }))),
    h("div", { class: "mix__legend" }, Object.entries(mix).map(([group, n]) =>
      h("span", {}, h("i", { class: `dot-${group}` }), `${GROUP_LABEL[group]} ${n}`)))));
}

async function setupPreferences() {
  const [{ data: prefs }, meta] = await Promise.all([api("/me/preferences"), catalogueMeta()]);
  const selected = new Set(prefs.favourite_genres);
  let lambda = prefs.fairness_lambda;

  const chips = document.getElementById("genre-chips");
  chips.replaceChildren(...meta.genres.filter((g) => g !== "unknown").map((genre) => h("button", {
    type: "button", class: "chip", "aria-pressed": String(selected.has(genre)),
    onClick: (event) => {
      selected.has(genre) ? selected.delete(genre) : selected.add(genre);
      event.currentTarget.setAttribute("aria-pressed", String(selected.has(genre)));
    },
  }, genre)));

  const segmented = document.getElementById("lambda-seg");
  const paint = () => [...segmented.children].forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.v) === lambda)));
  segmented.replaceChildren(...prefs.allowed_lambdas.map((value) => h("button", {
    type: "button", "data-v": value, onClick: () => { lambda = value; paint(); },
  }, String(value))));
  if (!prefs.allowed_lambdas.includes(lambda)) lambda = prefs.allowed_lambdas[0];
  paint();

  document.getElementById("prefs").addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await api("/me/preferences", { method: "PUT", body: { favourite_genres: [...selected], fairness_lambda: lambda } });
      toast("Preferences saved");
    } catch (error) { toast(error.message, true); }
  });
}

loadRated();
loadWatchlist();
refreshSummary();
setupPreferences().catch((error) => toast(error.message, true));
