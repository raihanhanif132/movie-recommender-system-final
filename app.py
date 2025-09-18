# Movie Recommender
# Model bundle: movie_model.pkl (keys: final_df, tfidf, tfidf_matrix)

import os, pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender System", page_icon="🍿", layout="wide")

# =========================
# CSS
# =========================
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700;800&display=swap');

:root {
  --ink:#1f2937; --muted:#6b7280; --brand:#4f46e5; --brand-2:#a855f7;
  --bg:#f7f7fb; --card:#ffffff; --border:rgba(0,0,0,.07);
  --shadow:0 10px 30px rgba(31,41,55,.08);
}

html, body, [class*="css"]{
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
  font-family:'Inter', -apple-system, BlinkMacSystemFont,'Segoe UI', Roboto, Oxygen, Ubuntu, 'Helvetica Neue', Arial, sans-serif;
  color:var(--ink); background:var(--bg);
}

/* Padding global konten utama */
div[data-testid="stAppViewContainer"] .main .block-container { padding-top: 1rem; }

/* Sembunyikan input teks bawaan Streamlit yang tidak dipakai */
section[data-testid="stMain"] div[data-testid="stTextInputRoot"],
section[data-testid="stMain"] div[data-testid="stSearchInput"],
section[data-testid="stMain"] div[data-testid="stTextAreaWithCounter"],
section[data-testid="stMain"] [data-baseweb="input"],
section[data-testid="stMain"] [data-baseweb="textarea"],
section[data-testid="stMain"] input[type="text"],
section[data-testid="stMain"] input[type="search"],
section[data-testid="stMain"] textarea {
  display:none!important; height:0!important; margin:0!important; padding:0!important; border:0!important; box-shadow:none!important;
}

/* Sidebar heading transparan */
div[data-testid="stSidebar"] h1, div[data-testid="stSidebar"] h2, div[data-testid="stSidebar"] h3,
div[data-testid="stSidebar"] [data-testid="stHeading"]{
  background:transparent!important; box-shadow:none!important; border:none!important;
  padding:0!important; margin:.25rem 0 .75rem 0!important; color:var(--ink);
}

/* Hero */
.hero{
  background:linear-gradient(135deg, rgba(79,70,229,.08), rgba(168,85,247,.08));
  border:1px solid var(--border); border-radius:16px; padding:18px 20px; box-shadow:var(--shadow);
}
.hero h3{ margin:0; font-weight:800; font-size:1.6rem; letter-spacing:-.02em; }
.hero .sub{ color:var(--muted); margin-top:6px; }

/* Kartu hasil */
.card { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:18px; box-shadow:var(--shadow); transition: all 0.2s ease-in-out;}
.card:hover { transform: translateY(-5px); box-shadow:0 15px 40px rgba(0,0,0,.1); }

.pill{ display:inline-block; padding:6px 10px; border-radius:999px; border:1px solid var(--border); background:#fff; margin-right:8px; }
.muted{ color:var(--muted); }
.title{ font-weight:800; font-size:1.05rem; color:#2a2f45; margin-bottom:4px; }
.genres{ color:var(--muted); font-size:.92rem; margin-bottom:8px; }
.similarity { color: #a855f7; font-weight: 700;}

/* Util: spacer untuk jarak konsisten */
.spacer-md{ height:16px; }
.spacer-lg{ height:24px; }
</style>
"""
st.markdown(BASE_CSS, unsafe_allow_html=True)

# =========================
# Util — spacer untuk jarak konsisten
# =========================
def spacer(size="md"):
    hcls = "spacer-lg" if size == "lg" else "spacer-md"
    st.markdown(f"<div class='{hcls}'></div>", unsafe_allow_html=True)

# =========================
# Load model artifacts
# =========================
@st.cache_resource(show_spinner=False)
def load_artifacts(path="movie_model.pkl"):
    if not os.path.exists(path):
        st.error(f"File '{path}' tidak ditemukan. Taruh pkl di folder yang sama dengan app.py.")
        st.stop()
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    final_df = bundle["final_df"].copy()
    tfidf = bundle["tfidf"]
    tfidf_matrix = bundle["tfidf_matrix"]
    return final_df, tfidf, tfidf_matrix

final_df, tfidf, tfidf_matrix = load_artifacts()
ALL_TITLES = final_df.index.tolist()

# =========================
# Utils
# =========================
def clean_genres(g):
    if isinstance(g, str) and g.startswith("[") and g.endswith("]"):
        try:
            gl = eval(g)
            if isinstance(gl, list): return ", ".join(map(str, gl))
        except Exception:
            return g
    if isinstance(g, (list,tuple,set)): return ", ".join(map(str, g))
    return "" if g is None else str(g)

def recommend(title, k=10):
    if title not in ALL_TITLES:
        raise KeyError(f"Judul '{title}' tidak ada dalam basis data.")
    idx = final_df.index.get_loc(title)
    scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    order = np.argsort(scores)[::-1]
    order = order[order != idx][:k]
    rec_titles = [final_df.index[i] for i in order]
    simvals = scores[order]
    out = final_df.loc[rec_titles, ["genres","overview"]].copy()
    out.insert(0, "title", rec_titles)
    out["genres"] = out["genres"].map(clean_genres)
    out["similarity"] = simvals
    out.index = range(1, len(out)+1)
    return out[["title","genres","overview","similarity"]]

# =========================
# Sidebar
# =========================
with st.sidebar:
    st.markdown("## Opsi")
    spacer("md")  # jarak setelah heading

    if "topn" not in st.session_state: st.session_state.topn = 10
    if "chosen_title" not in st.session_state: st.session_state.chosen_title = None

    # Kandidat judul (populer)
    if "popularity" in final_df.columns:
        popular_titles = final_df.sort_values("popularity", ascending=False).index[:25000].tolist()
    else:
        popular_titles = ALL_TITLES[:25000]

    # Selectbox
    chosen_title = st.selectbox(
        "Ketik atau Pilih Judul Film:",
        options=popular_titles,
        index=None,
        placeholder="Masukkan Judul Film",
        help="Ketik atau pilih judul film yang tersedia untuk direkomendasikan oleh sistem.",
        key="chosen_title"
    )
    spacer("lg")  # jarak antar widget

    # Slider
    topn = st.slider("Jumlah Rekomendasi:", 1, 20, step=1, key="topn")
    spacer("lg")  # jarak sebelum tombol

    # Tombol
    go = st.button("🎬 Tampilkan Rekomendasi", use_container_width=True,
                   disabled=(chosen_title is None))

# =========================
# Hero
# =========================
st.markdown(
    """
    <div class="hero">
      <h3>🍿 Movie Recommender System</h3>
      <div class="sub">Temukan rekomendasi film berdasarkan film yang kamu pilih.</div>
    </div>
    """,
    unsafe_allow_html=True
)
spacer("lg")  # jarak setelah hero

# =========================
# Cara Kerja 
# =========================
with st.expander("ℹ️ Cara Kerja Sistem Rekomendasi", expanded=False):
    st.markdown("""
- Sistem mengubah konten film (genre, sinopsis, kata kunci, sutradara, aktor) menjadi vektor **TF‑IDF** untuk menilai pentingnya kata.
- Kemiripan antarfilm dihitung dengan **Cosine Similarity**; makin tinggi nilainya, makin mirip dua film.
- Saat pengguna memilih judul, sistem membandingkannya dengan semua film dalam dataset dan mengurutkan berdasarkan skor kemiripan.
- Relevansi rekomendasi bergantung pada kualitas dan kelengkapan dataset.
""")

spacer("lg")  # jarak konsisten sebelum area hasil

# Sediakan wadah di BAWAH expander untuk menaruh hasil
results_container = st.container()

# =========================
# Main — render hasil di container
# =========================
if go and chosen_title:
    with st.spinner("Mencari film yang mirip…"):
        results = recommend(chosen_title, k=topn)

    with results_container:
        st.markdown(
            f"<span class='pill' style='background:#eef2ff; color:#3949ab; font-weight:700;'>Menampilkan {len(results)} Rekomendasi Film</span> "
            f"<span class='muted'>untuk</span> "
            f"<span style='font-weight:800; color:#26266d'>{chosen_title}</span>",
            unsafe_allow_html=True
        )
        spacer("md")

        for i, row in results.iterrows():
            similarity_percentage = round(row['similarity'] * 100, 1)
            st.markdown(
                f"""
                <div class="card" style="margin-bottom:16px">
                  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <div class="pill">#{i}</div>
                    <div class="muted">similarity: {similarity_percentage}%</div>
                  </div>
                  <div class="title">{row['title']}</div>
                  <div class="genres">{row['genres'] or '-'}</div>
                  <div style="line-height:1.65">{(row['overview'] or '').strip()}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

spacer("lg")  # jarak seragam sebelum footer

# =========================
# Footer 
# =========================
footer_css = """
<style>
    .footer {
        background-color: #f7f7fb;
        padding: 20px;
        text-align: center;
        color: #6b7280;
        font-size: 0.9rem;
        border-top: 1px solid rgba(0,0,0,.07);
        margin-top: 0; /* jarak dikontrol via spacer di atas */
    }
    .footer a { color: #4f46e5; text-decoration: none; }
    .footer a:hover { text-decoration: underline; }
</style>
"""
st.markdown(footer_css, unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
        <p>&copy; 2025 Movie Recommender System</p>
        <p>Created by Raihan Musyaffa Hanif | 51422357</p>
        <p>Built with <a href="https://www.streamlit.io" target="_blank">Streamlit</a> &amp; <a href="https://github.com" target="_blank">GitHub</a></p>
    </div>
    """,
    unsafe_allow_html=True
)
