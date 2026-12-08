import { api, catalogueMeta } from "./api.js";
import { GROUP_LABEL, clear, errorState, h, initPage, posterTile, queryParams, skeletonPosters, stateBlock } from "./ui.js";

await initPage({ active: "discover" });

const PER_PAGE = 30;
const state = { q: "", genre: "", group: "", decade: "", sort: "popularity", page: 1 };
Object.assign(state, Object.fromEntries(Object.entries(queryParams()).filter(([k]) => k in state && k !== "page")));

const results = document.getElementById("results");
const countLine = document.getElementById("count");
const more = document.getElementById("more");
const searchInput = document.getElementById("q");
let requestToken = 0;

function syncUrl() {
  const params = new URLSearchParams(Object.entries(state).filter(([k, v]) => v && k !== "page" && !(k === "sort" && v === "popularity")));
  history.replaceState(null, "", params.size ? `?${params}` : window.location.pathname);
}

async function load({ append = false } = {}) {
  const token = ++requestToken;
  if (!append) {
    state.page = 1;
    clear(results).append(...skeletonPosters(12));
    countLine.textContent = "";
    clear(more);
  }
  syncUrl();
  try {
    const { data, meta } = await api("/movies", {
      params: { q: state.q, genre: state.genre, group: state.group, decade: state.decade, sort: state.sort,
                page: state.page, per_page: PER_PAGE },
    });
    if (token !== requestToken) return;
    if (!append) clear(results);
    if (!meta.total) {
      results.append(stateBlock("No films match", "Try a shorter title or remove a filter.",
        h("button", { class: "btn btn--small", onClick: resetFilters }, "Reset filters")));
      countLine.textContent = "0 films";
      return;
    }
    results.append(...data.map(posterTile));
    const shown = Math.min(state.page * PER_PAGE, meta.total);
    countLine.textContent = `${shown} of ${meta.total} films`;
    clear(more);
    if (state.page < meta.pages) {
      more.append(h("button", { class: "btn", onClick: () => { state.page += 1; load({ append: true }); } }, "Show more"));
    }
  } catch (error) {
    if (token !== requestToken) return;
    clear(results).append(errorState(error, () => load()));
  }
}

function singleSelect(listId, options, key) {
  const list = document.getElementById(listId);
  const paint = () => [...list.querySelectorAll("button")].forEach((b) =>
    b.setAttribute("aria-pressed", String((b.dataset.value || "") === state[key])));
  list.replaceChildren(...options.map(([value, label]) => h("li", {},
    h("button", { type: "button", "data-value": value, onClick: () => { state[key] = value; paint(); load(); } }, label))));
  paint();
  return paint;
}

const meta = await catalogueMeta();
const paintGenre = singleSelect("genre-list", [["", "All"], ...meta.genres.filter((g) => g !== "unknown").map((g) => [g, g])], "genre");
const paintGroup = singleSelect("group-list", [["", "Everything"], ...meta.groups.map((g) => [g, GROUP_LABEL[g]])], "group");

const decade = document.getElementById("decade");
decade.replaceChildren(h("option", { value: "" }, "Any decade"), ...meta.decades.map((d) => h("option", { value: d }, `${d}s`)));
decade.value = state.decade;
decade.addEventListener("change", () => { state.decade = decade.value; load(); });

const sort = document.getElementById("sort");
sort.value = state.sort;
sort.addEventListener("change", () => { state.sort = sort.value; load(); });

searchInput.value = state.q;
let debounce;
searchInput.addEventListener("input", () => {
  clearTimeout(debounce);
  debounce = setTimeout(() => { state.q = searchInput.value.trim(); load(); }, 250);
});
document.getElementById("search").addEventListener("submit", (event) => event.preventDefault());

function resetFilters() {
  Object.assign(state, { q: "", genre: "", group: "", decade: "", sort: "popularity" });
  searchInput.value = ""; decade.value = ""; sort.value = "popularity";
  paintGenre(); paintGroup();
  load();
}
document.getElementById("reset").addEventListener("click", resetFilters);

load();
