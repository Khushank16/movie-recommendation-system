"""CINEVERSE: content-based movie discovery using a pre-fitted TF-IDF model."""
import difflib, hashlib, html, json, os, pickle, textwrap
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CINEVERSE", page_icon="🎬", layout="wide")
BASE = Path(__file__).parent
PAGES = {"Home": "🏠", "Discover Movies": "🧭", "Recommendations": "✨", "About Project": "ℹ️"}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&display=swap');
h1,h2,h3,.title,.brand{font-family:'Bricolage Grotesque',system-ui,sans-serif!important}
footer,#MainMenu,[data-testid="stDecoration"]{display:none}
[data-testid="stHeader"]{background:transparent}
.brand{font-size:1.7rem;font-weight:800;color:#8B5CF6}
.muted{color:#A1A1AA}
.hero{padding:4rem 2rem;border-radius:24px;margin-bottom:1.5rem;background:radial-gradient(ellipse at 50% -20%,#8B5CF655,transparent 65%),#11131A}
.hero h1{font-size:clamp(2.2rem,6vw,4.5rem);line-height:1.02;max-width:14ch;padding:.5rem 0}
.card{background:#171923;border-radius:16px;overflow:hidden;box-shadow:0 10px 30px #0008;margin-top:.5rem;transition:transform .2s}
.card:hover{transform:translateY(-5px);box-shadow:0 14px 34px #8B5CF640}
.poster{aspect-ratio:2/3;width:100%;object-fit:cover;display:block}
.body{padding:.8rem;height:11.5rem;overflow:hidden;font-size:.82rem}
.title{font-size:1rem;font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.clamp{display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}
.stButton button{width:100%;border-radius:10px}
.stButton button[kind="primary"]{background:linear-gradient(90deg,#8B5CF6,#6366F1);border:0}
@media (prefers-reduced-motion:reduce){.card{transition:none}}
</style>"""

# ---------- Data ----------
@st.cache_resource(show_spinner="Loading the movie model…")
def load_artifacts():
    """Load the pickles read-only and verify they belong together. Only load pickles you trust."""
    names = ["df", "movie_df", "indices", "tfidf_matrix", "tfidf_vectorizer"]
    art = {}
    for n in names:
        with open(BASE / f"{n}.pkl", "rb") as f:
            art[n] = pickle.load(f)
    df, mdf, ix, X = art["df"], art["movie_df"], art["indices"], art["tfidf_matrix"]
    need = {"genres", "title", "overview", "tagline", "vote_average", "popularity", "tags"}
    if missing := need - set(df.columns):
        raise ValueError(f"df.pkl is missing columns: {', '.join(missing)}")
    if not (len(df) == len(mdf) == len(ix) == X.shape[0]
            and np.array_equal(df.title.values, mdf.title.values)
            and np.array_equal(df.tags.values, mdf.tags.values)
            and np.array_equal(df.title.values[ix.values], ix.index.values)
            and X.shape[1] == len(art["tfidf_vectorizer"].vocabulary_)):
        raise ValueError("The pickle files are not aligned with each other.")
    meta = df.drop(columns="tags").reset_index(drop=True)
    for c in ["title", "genres", "overview", "tagline"]:
        meta[c] = meta[c].fillna("").astype(str).map(html.unescape).str.strip()
    meta.loc[meta.overview.str.lower().isin(["no overview found.", "no overview"]), "overview"] = ""
    for c in ["popularity", "vote_average"]:  # popularity mixes strings and floats
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
    return meta, X

@st.cache_data
def search_titles(query):
    """Exact, then prefix, then substring matches (by popularity); typo matching as fallback."""
    q = query.strip().casefold()
    if not q:
        return []
    low = META.title.str.casefold()
    hits = META[low.str.contains(q, regex=False) & (low != "")]
    if hits.empty:
        close = difflib.get_close_matches(q, low.unique(), n=8, cutoff=0.7)
        hits = META[low.isin(close)]
    h = hits.title.str.casefold()
    rank = np.where(h == q, 0, np.where(h.str.startswith(q), 1, 2))
    hits = hits.assign(rank=rank).sort_values(["rank", "popularity"], ascending=[True, False])
    return hits.drop_duplicates(["title", "overview"]).head(30).index.tolist()

@st.cache_data
def recommend_movies(i, n=10):
    """Top-n (row, cosine score) pairs. Works on row numbers, so duplicate titles are safe."""
    scores = cosine_similarity(X[i], X).ravel()
    seen = {(META.title[i], META.overview[i])}
    out = []
    for j in np.argsort(-scores, kind="stable"):
        if scores[j] <= 0 or len(out) == n:
            break
        key = (META.title[j], META.overview[j])
        if j != i and key not in seen and key[0]:
            seen.add(key)
            out.append((int(j), float(scores[j])))
    return out

# ---------- Posters (optional) ----------
def api_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return os.getenv("TMDB_API_KEY", "")

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(title, overview, _key):
    """The dataset has no TMDB IDs, so accept a result only if title AND plot agree."""
    url = "https://api.themoviedb.org/3/search/movie?" + urlencode({"api_key": _key, "query": title})
    with urlopen(url, timeout=4) as r:
        results = json.load(r).get("results", [])
    words = set(overview.casefold().split())
    for m in results:
        other = set(m.get("overview", "").casefold().split())
        if (m.get("title", "").casefold() == title.casefold() and m.get("poster_path")
                and words and len(words & other) / len(words) >= 0.5):
            return "https://image.tmdb.org/t/p/w500" + m["poster_path"]
    return None

def get_movie_poster(row):
    key = api_key()
    if key:
        try:
            return fetch_poster(row.title, row.overview, key)
        except Exception:  # network or bad key: not cached, fall back to a title card
            pass
    return None

# ---------- UI ----------
def go(page, movie=None):
    st.session_state.page = page
    if movie is not None:
        st.session_state.movie = movie

# genre: (hue, motif drawn in a 200x170 area)
ART = {
    "Horror": (0, '<circle cx="100" cy="80" r="55"/><circle cx="125" cy="65" r="50" fill="#08090D"/>'),
    "Science Fiction": (195, '<circle cx="100" cy="85" r="38"/><ellipse cx="100" cy="85" rx="75" ry="20" fill="none" stroke="#fff" stroke-width="5"/>'),
    "Romance": (335, '<path d="M100 145C10 85 45 15 100 60C155 15 190 85 100 145Z"/>'),
    "Action": (20, '<path d="M115 10L55 95H95L80 160L150 65H108Z"/>'),
    "Adventure": (140, '<path d="M15 145L75 45L110 100L135 65L185 145Z"/>'),
    "Animation": (45, '<path d="M100 15L118 65L172 68L130 102L145 155L100 124L55 155L70 102L28 68L82 65Z"/>'),
    "Comedy": (50, '<circle cx="100" cy="85" r="62"/><path d="M65 100Q100 145 135 100" fill="none" stroke="#08090D" stroke-width="10"/>'),
    "Thriller": (265, '<path d="M15 85Q100 15 185 85Q100 155 15 85Z"/><circle cx="100" cy="85" r="24" fill="#08090D"/>'),
    "Crime": (220, '<circle cx="85" cy="70" r="42" fill="none" stroke="#fff" stroke-width="12"/><path d="M115 100L160 150" stroke="#fff" stroke-width="16"/>'),
    "Drama": (250, '<path d="M45 30H155V85Q150 140 100 155Q50 140 45 85Z"/>'),
}
DEFAULT_ART = (260, '<rect x="35" y="40" width="130" height="95" rx="10"/><path d="M85 65L125 88L85 110Z" fill="#08090D"/>')

def make_thumbnail(row):
    """Original SVG artwork per movie. Not the film's real poster."""
    hue, motif = next((v for g, v in ART.items() if g in row.genres), DEFAULT_ART)
    hue += int(hashlib.md5(row.title.encode()).hexdigest(), 16) % 30 - 15
    lines = textwrap.wrap(row.title, 15)
    if len(lines) > 3:
        lines = lines[:2] + [lines[2][:13] + "…"]
    text = "".join(f'<text x="14" y="{285 - 24 * (len(lines) - 1 - n)}">{html.escape(t)}</text>' for n, t in enumerate(lines))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 300"><rect width="200" height="300" fill="#11131A"/>'
           f'<rect width="200" height="300" fill="hsl({hue},65%,45%)" opacity=".55"/>'
           f'<g transform="translate(0,25)" fill="#fff" opacity=".75">{motif}</g>'
           f'<g fill="#fff" font-family="sans-serif" font-size="20" font-weight="bold">{text}</g></svg>')
    return "data:image/svg+xml;charset=utf-8," + quote(svg)

def poster_html(row):
    url = get_movie_poster(row) or make_thumbnail(row)
    return f'<img class="poster" src="{url}" alt="{html.escape(row.title)}">'

def render_movie_card(i, key, score=None):
    row = META.loc[i]
    rating = f"★ {row.vote_average:.1f}" if row.vote_average > 0 else "Not rated"
    match = f" | similarity {score:.2f}" if score is not None else ""
    st.markdown(f'<div class="card">{poster_html(row)}<div class="body"><div class="title">{html.escape(row.title)}</div>'
                f'<div class="muted">{html.escape(row.genres)}</div><div>{rating}{match}</div>'
                f'<div class="muted clamp">{html.escape(row.overview)}</div></div></div>', unsafe_allow_html=True)
    st.button("Explore", key=key, on_click=go, args=("Recommendations", i))

def grid(items, prefix):
    for start in range(0, len(items), 5):
        for col, (i, score) in zip(st.columns(5), items[start:start + 5]):
            with col:
                render_movie_card(i, f"{prefix}{i}", score)

def label(i):
    r = META.loc[i]
    hint = r.overview[:50] + "…" if (META.title == r.title).sum() > 1 and r.overview else r.genres
    return f"{r.title} ({hint})" if hint else r.title

def movie_search(prefix):
    q = st.text_input("Movie title", placeholder="Type a title and press Enter", key=f"{prefix}q")
    matches = search_titles(q)
    if q.strip() and not matches:
        st.warning("No title matches that. Check the spelling or try fewer words.")
    pick = st.selectbox("Matching movies", matches, format_func=label, key=f"{prefix}pick{q}", disabled=not matches)
    st.button("Recommend movies", type="primary", key=f"{prefix}go", disabled=pick is None,
              on_click=go, args=("Recommendations", pick))

def get_movie_details(i):
    r = META.loc[i]
    left, right = st.columns([1, 3])
    left.markdown(f'<div class="card">{poster_html(r)}</div>', unsafe_allow_html=True)
    with right:
        st.title(r.title)
        if r.tagline: st.markdown(f"*{html.escape(r.tagline)}*", unsafe_allow_html=True)
        facts = [r.genres] if r.genres else []
        if r.vote_average > 0: facts.append(f"Rating {r.vote_average:.1f}/10")
        if pd.notna(r.popularity): facts.append(f"Popularity {r.popularity:.1f}")
        st.markdown(f'<p class="muted">{html.escape(" | ".join(facts))}</p>', unsafe_allow_html=True)
        if r.overview: st.write(r.overview)

def render_home_page():
    st.markdown('<div class="hero"><div class="brand">CINEVERSE</div><div class="muted">Discover Beyond the Screen.</div>'
                '<h1>Your Next Favourite Movie Awaits</h1><p class="muted">Discover movies tailored to your taste using '
                'intelligent content-based recommendations.</p></div>', unsafe_allow_html=True)
    movie_search("home")

def render_recommendations_page():
    with st.expander("Search for a movie", expanded="movie" not in st.session_state):
        movie_search("rec")
    if "movie" not in st.session_state:
        return
    i = st.session_state.movie
    get_movie_details(i)
    st.subheader("Recommended for you")
    with st.spinner("Comparing movies…"):
        recs = recommend_movies(i)
        if recs:
            grid(recs, "r")
        else:
            st.info("This movie has too little text to compare. Try another title.")

def render_discover_page():
    st.title("Discover Movies")
    genres = ["Action","Adventure","Animation","Comedy","Crime","Documentary","Drama","Family",
                    "Fantasy","History","Horror","Music","Mystery","Romance","Science Fiction","Thriller","War","Western"]
    genre = st.selectbox("Genre", ["All genres"] + genres)
    pool = META[META.title != ""].drop_duplicates(["title", "overview"])
    if genre != "All genres":
        pool = pool[pool.genres.str.contains(genre, regex=False)]
    st.caption(f"{len(pool):,} movies")
    view = st.radio("Show", ["Popular", "Top rated"], horizontal=True)
    if view == "Top rated":
        pool = pool[pool.popularity >= META.popularity.quantile(0.95)]
        st.caption("Highest ratings among the 5% most popular titles. The dataset has no vote counts.")
    order = "popularity" if view == "Popular" else "vote_average"
    grid([(i, None) for i in pool.nlargest(10, order).index], "d")

def render_about_page():
    st.title("About CINEVERSE")
    st.markdown(f"""
CINEVERSE recommends movies whose descriptions resemble one you pick.

**Content-based filtering** uses the movie's own text, not other viewers' behaviour.

**TF-IDF** turns each movie's tags into a weighted vector: terms frequent in one movie but rare overall count more.
This model has {X.shape[1]:,} one- and two-word features across {X.shape[0]:,} movies.

**Cosine similarity** measures the angle between two vectors. Only the selected movie's row is compared, so no full similarity matrix is built.

**Limits:** it matches wording, not quality or taste, and it has not been evaluated against user ratings.

**Built with** Python, Streamlit, Pandas, NumPy, SciPy and scikit-learn.""")
    if api_key():
        st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")

# ---------- App ----------
st.markdown(CSS, unsafe_allow_html=True)
try:
    META, X = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing model file: {Path(e.filename).name}. Put all five .pkl files next to app.py.")
    st.stop()
except Exception as e:
    st.error(f"Could not load the model files. They may be corrupted or built with other library versions. Details: {e}")
    st.stop()

st.session_state.setdefault("page", "Home")
with st.sidebar:
    st.markdown('<div class="brand">🎬 CINEVERSE</div><p class="muted">Discover Beyond the Screen.</p>', unsafe_allow_html=True)
    for name, icon in PAGES.items():
        st.button(f"{icon}  {name}", key=f"nav{name}", on_click=go, args=(name,),
                  type="primary" if st.session_state.page == name else "secondary")

{"Home": render_home_page, "Discover Movies": render_discover_page,
 "Recommendations": render_recommendations_page, "About Project": render_about_page}[st.session_state.page]()
