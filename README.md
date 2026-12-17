# CINEVERSE: Movie Recommendation System

A content-based movie recommender using NLP, built with Python and Streamlit.

**Live demo:** https://movie-recommendation-system-sy6uotutp6ccjjd6r2u6de.streamlit.app

## Features
- Title search with fallback for spelling mistakes
- 10 similar movies for a selected film, with similarity scores
- Movie details: genres, rating, popularity, tagline and overview
- Discover page with genre filter, popular and top-rated views
- Generated genre thumbnails, with optional TMDB posters

## How it works
1. Movie text was preprocessed with NLP (NLTK) into tags when the model was built.
2. Each movie's text tags are represented as a TF-IDF vector (50,000 one- and two-word features, 45,447 movies).
3. Cosine similarity compares the selected movie with all others.
4. The closest matches are returned, excluding the movie itself and duplicate rows.

## Tech stack
Python, Streamlit, Pandas, NumPy, SciPy, scikit-learn, NLTK (model preprocessing)

## Run locally
Use Python 3.10 to 3.13.

```bash
# Download or clone this repository, then open its folder in a terminal
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The five `.pkl` model files must be in the same folder as `app.py`.

For TMDB posters, set `TMDB_API_KEY` as an environment variable or Streamlit secret. Never commit the key.

## Project structure
```
app.py
requirements.txt
.streamlit/config.toml
df.pkl  movie_df.pkl  indices.pkl  tfidf_matrix.pkl  tfidf_vectorizer.pkl
```

## Limitations
- Matches wording in movie descriptions, not quality or personal taste.
- Some recommendations are weak, especially when similarity scores are low.
- Not yet evaluated against user ratings.
- The dataset has no vote counts, so "Top rated" is limited to the 5% most popular titles.

This is an independent portfolio project, not affiliated with Cineverse Corp.
