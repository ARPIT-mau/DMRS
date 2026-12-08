import { api } from "./api.js";
import { GROUP_LABEL, clear, errorState, h, initPage, movieUrl, pct, poster, queryParams, rateControl, stateBlock, watchlistToggle } from "./ui.js";

const user = await initPage({ auth: "required", active: "recommendations" });

const LAMBDAS = [0, 0.1, 0.2, 0.3, 0.5];
const LENGTHS = [10, 20];
const params = queryParams();
const state = { lambda: null, k: LENGTHS.includes(Number(params.k)) ? Number(params.k) : 10 };
if (params.lambda !== undefined && LAMBDAS.includes(Number(params.lambda))) state.lambda = Number(params.lambda);

const list = document.getElementById("list");
const note = document.getElementById("mode-note");
const summary = document.getElementById("summary");
let token = 0;

const MODE_NOTES = {
  personalised: "Ranked from your ratings using content, neighbour and item signals.",
  genre_cold_start: "You haven't rated anything yet, so these follow your favourite genres. Rate a few films to personalise them.",
  popularity_cold_start: "You haven't rated anything or chosen genres yet, so these are the most-rated films. Rate a few to get started.",
};

const REASONS = {
  content: "Close in genre and era to films you rated highly.",
  user: "Liked by viewers whose ratings resemble yours.",
  item: "Often rated highly by people who liked films you rated.",
};

function segmented(host, values, current, onPick) {
  const paint = (value) => [...host.children].forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.v) === value)));
  host.replaceChildren(...values.map((value) => h("button", {
    type: "button", "data-v": value, onClick: () => { onPick(value); paint(value); },
  }, String(value))));
  paint(current);
}

function signalBar(label, value) {
  return h("div", { class: "signal" }, h("span", {}, label), h("i", { title: `${label}: ${(value * 100).toFixed(0)}` }, h("b", { style: `width:${value * 100}%` })));
}

function row(movie, rec) {
  const strongest = Object.entries(movie.components || {}).sort((a, b) => b[1] - a[1])[0];
  const reason = movie.components && Object.keys(movie.components).length
    ? REASONS[strongest[0]]
    : (rec.mode === "genre_cold_start" ? "Matches your favourite genres and is well rated by others." : "Among the most-rated films in the catalogue.");

  let shift = null;
  if (state.lambdaEffective > 0) {
    if (movie.rank_change > 0) shift = h("p", { class: "rec__shift" }, `↑ ${movie.rank_change} places, from #${movie.conventional_rank} in the conventional ranking`);
    else if (movie.rank_change < 0) shift = h("p", { class: "rec__shift rec__shift--none" }, `↓ ${-movie.rank_change}, from #${movie.conventional_rank}`);
    else shift = h("p", { class: "rec__shift rec__shift--none" }, `Unchanged at #${movie.conventional_rank}`);
  }
  return h("li", { class: "rec" },
    h("span", { class: "rec__rank mono" }, String(movie.rank)),
    poster(movie),
    h("div", {},
      h("a", { class: "rec__title", href: movieUrl(movie) }, movie.title),
      h("div", { class: "rec__meta" },
        h("span", {}, `${movie.year} · ${movie.genres.join(", ")}`),
        h("span", { class: `tag tag--${movie.popularity_group}` }, `${GROUP_LABEL[movie.popularity_group]} · ${movie.rating_count} ratings`)),
      h("p", { class: "rec__reason" }, reason),
      movie.components && Object.keys(movie.components).length
        ? h("div", { class: "signals" }, signalBar("Content", movie.components.content), signalBar("Users", movie.components.user), signalBar("Items", movie.components.item))
        : null,
      shift),
    h("div", { class: "rec__actions" }, rateControl(movie, user), watchlistToggle(movie, user)));
}

async function load() {
  const mine = ++token;
  clear(list).append(...Array.from({ length: 5 }, () => h("div", { class: "skeleton", style: "height:112px;margin-bottom:12px" })));
  try {
    const { data } = await api("/recommendations", { params: { k: state.k, lambda: state.lambda } });
    if (mine !== token) return;
    state.lambdaEffective = data.lambda;
    if (state.lambda === null) {
      state.lambda = LAMBDAS.includes(data.lambda) ? data.lambda : null;
      segmented(document.getElementById("lambda-seg"), LAMBDAS, data.lambda, pickLambda);
    }
    note.textContent = MODE_NOTES[data.mode];
    clear(list);

    if (data.mode !== "personalised") {
      list.append(h("div", { class: "notice" },
        h("p", {}, "Recommendations improve quickly with feedback. "),
        h("p", {}, h("a", { href: "/pages/discover.html" }, "Rate some films in Discover"), " or set favourite genres on your ",
          h("a", { href: "/pages/dashboard.html" }, "dashboard"), ".")));
    }
    if (!data.items.length) {
      list.append(stateBlock("Nothing to recommend", "You have rated every film we could rank."));
      summary.textContent = "";
      return;
    }
    const tail = data.items.filter((m) => m.popularity_group === "long_tail").length;
    summary.textContent = `λ = ${data.lambda} · ${tail} of ${data.items.length} are long-tail films · ${data.n_ratings} of your ratings used. `
      + (data.lambda > 0 ? "Re-ranking only reorders the strongest candidates." : "No fairness adjustment applied.");
    list.append(h("ol", { class: "recs" }, data.items.map((movie) => row(movie, data))));
  } catch (error) {
    if (mine === token) clear(list).append(errorState(error, load));
  }
}

function pickLambda(value) { state.lambda = value; load(); }

segmented(document.getElementById("k-seg"), LENGTHS, state.k, (value) => { state.k = value; load(); });
segmented(document.getElementById("lambda-seg"), LAMBDAS, state.lambda ?? -1, pickLambda);
load();
