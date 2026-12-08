import { api } from "./api.js";
import { GROUP_LABEL, caption, clear, errorState, h, initPage, pct, poster, queryParams, rateControl, stateBlock, watchlistToggle } from "./ui.js";

const user = await initPage({ active: "discover" });
const detail = document.getElementById("detail");
const id = Number(queryParams().id);

const METHOD_NOTES = {
  content: "Nearest neighbours in TF-IDF space built from genres, era and title words.",
  audience: "Films that people who rated this one tend to rate similarly (item-based collaborative filtering).",
};

function popularityNote(movie) {
  if (!movie.rating_count) return "No ratings in the training data, so this film is placed using content similarity only.";
  const text = {
    popular: "This is one of the most-rated films in the catalogue, so conventional recommenders surface it often.",
    medium: "A mid-list film: rated often enough to be recommended, but not a default pick.",
    long_tail: "A long-tail film. It has a small audience, which makes it easy for popularity-driven recommenders to overlook.",
  };
  return text[movie.popularity_group];
}

async function loadMovie() {
  if (!Number.isInteger(id) || id < 1) {
    clear(detail).append(stateBlock("No film selected", "Pick a title from the catalogue.",
      h("a", { class: "btn btn--small", href: "/pages/discover.html" }, "Browse films")));
    return null;
  }
  try {
    const { data: movie } = await api(`/movies/${id}`);
    document.title = `${movie.title} · FairFlix`;
    clear(detail).append(h("article", { class: "detail" },
      h("div", { class: "detail__poster" }, poster(movie, { link: false })),
      h("div", { class: "detail__body" },
        h("p", { class: "label" }, "Film"),
        h("h1", {}, movie.title),
        h("p", { class: "detail__sub" }, `${movie.year} · ${movie.genres.join(", ")}`),
        h("dl", { class: "facts" },
          h("div", {}, h("dt", {}, "Average rating"),
            h("dd", { class: "mono" }, movie.avg_rating ? movie.avg_rating.toFixed(2) : "–", h("small", {}, "of 5, training data"))),
          h("div", {}, h("dt", {}, "Ratings"),
            h("dd", { class: "mono" }, String(movie.rating_count), h("small", {}, "in training data"))),
          h("div", {}, h("dt", {}, "Popularity"),
            h("dd", {}, GROUP_LABEL[movie.popularity_group], h("small", { class: "mono" }, `score ${movie.popularity_score.toFixed(2)}`)))),
        h("div", { class: "actions" },
          h("div", {}, h("span", { class: "label" }, user ? "Your rating" : "Rate this film"), rateControl(movie, user)),
          h("div", {}, h("span", { class: "label" }, "Watchlist"), watchlistToggle(movie, user))),
        h("p", { class: "pop-note" }, popularityNote(movie)),
        movie.imdb_url ? h("p", { class: "detail__links" }, h("a", { href: movie.imdb_url, rel: "noopener noreferrer", target: "_blank" }, "IMDb page")) : null)));
    return movie;
  } catch (error) {
    clear(detail).append(error.status === 404
      ? stateBlock("Film not found", "That title isn't in the catalogue.", h("a", { class: "btn btn--small", href: "/pages/discover.html" }, "Browse films"))
      : errorState(error, loadMovie));
    return null;
  }
}

async function loadSimilar(method) {
  const strip = clear(document.getElementById("strip"));
  document.getElementById("method-note").textContent = METHOD_NOTES[method];
  strip.append(...Array.from({ length: 6 }, () => h("div", { class: "skeleton", style: "aspect-ratio:2/3" })));
  try {
    const { data } = await api(`/movies/${id}/similar`, { params: { method, k: 12 } });
    clear(strip);
    if (!data.length) {
      strip.append(stateBlock("Nothing to compare", method === "audience"
        ? "This film has no ratings yet, so there is no audience signal."
        : "No similar films were found."));
      return;
    }
    strip.append(...data.map((movie) => {
      const cap = caption(movie);
      cap.querySelector(".caption__meta").append(" · ", h("span", { class: "match" }, pct(movie.similarity)));
      return h("div", { class: "tile" }, poster(movie), cap);
    }));
  } catch (error) { clear(strip).append(errorState(error, () => loadSimilar(method))); }
}

const movie = await loadMovie();
if (movie) {
  document.getElementById("similar-section").hidden = false;
  const seg = document.getElementById("method-seg");
  seg.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-method]");
    if (!button) return;
    [...seg.children].forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
    loadSimilar(button.dataset.method);
  });
  loadSimilar("content");
}
