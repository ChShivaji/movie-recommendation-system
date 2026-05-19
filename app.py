import streamlit as st
import pandas as pd
from src.recommender import MovieRecommender

# Set page config for Netflix-style look
st.set_page_config(
    page_title="Cinematch | Premium Recommendations",
    page_icon="🍿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Premium CSS without external images or iframes
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Helvetica+Neue:wght@400;700;900&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        background-color: #141414;
        color: #e5e5e5;
    }
    
    .stApp {
        background-color: #141414;
    }

    h1 {
        color: #e50914;
        font-weight: 900;
        font-size: 3.5rem;
        letter-spacing: -1px;
    }
    
    h2, h3 {
        color: #e5e5e5;
        font-weight: 700;
    }

    .movie-card {
        background-color: #181818;
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 20px;
        border: 1px solid #333;
        display: flex;
        flex-direction: column;
        height: 100%;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    .movie-card:hover {
        transform: translateY(-10px) scale(1.03);
        box-shadow: 0 15px 30px rgba(229, 9, 20, 0.4);
        border-color: #e50914;
    }

    /* CSS Typography Poster */
    .typography-poster {
        width: 100%;
        height: 350px;
        background: linear-gradient(135deg, #111 0%, #2a0808 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 20px;
        border-bottom: 3px solid #e50914;
        transition: transform 0.5s ease;
    }
    
    .movie-card:hover .typography-poster {
        transform: scale(1.05);
    }
    
    .typography-title {
        font-size: 2.2rem;
        font-weight: 900;
        color: white;
        text-transform: uppercase;
        line-height: 1.1;
        text-shadow: 2px 2px 10px rgba(0,0,0,0.8);
    }

    .movie-info {
        padding: 15px;
        flex-grow: 1;
        display: flex;
        flex-direction: column;
        background: linear-gradient(to top, #111 0%, #181818 100%);
    }

    .movie-rating {
        color: #46d369;
        font-weight: bold;
        font-size: 0.95rem;
        margin-bottom: 5px;
    }

    .movie-genres {
        font-size: 0.85rem;
        color: #aaa;
        margin-bottom: 15px;
        flex-grow: 1;
    }
    
    .source-badge {
        font-size: 0.75rem;
        padding: 4px 8px;
        background-color: rgba(229, 9, 20, 0.2);
        color: #e50914;
        border-radius: 4px;
        display: inline-block;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .stButton>button {
        background: linear-gradient(90deg, #e50914 0%, #b20710 100%);
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-size: 1.1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(229, 9, 20, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(229, 9, 20, 0.6);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models_v6():
    try:
        import importlib
        import src.recommender
        importlib.reload(src.recommender)
        rec = src.recommender.MovieRecommender()
        return rec
    except Exception as e:
        st.error(str(e))
        return None

recommender = load_models_v6()

if not recommender:
    st.error("Models not found! Please run `python src/train_model.py` first.")
    st.stop()

st.markdown("<h1>Cinematch</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 1.2rem; color: #808080; margin-bottom: 30px;'>Discover your next favorite movie.</p>", unsafe_allow_html=True)

movie_list = sorted(recommender.movies['Title'].tolist())
selected_movie = st.selectbox(
    "Search any movie...",
    movie_list,
    index=movie_list.index("Pirates of the Caribbean: At World's End") if "Pirates of the Caribbean: At World's End" in movie_list else 0,
    label_visibility="collapsed"
)

if st.button("Play Next ▶"):
    st.markdown("<br>", unsafe_allow_html=True)
    
    recommendations = recommender.get_recommendations(selected_movie, top_n=5)
    
    if recommendations.empty:
        st.error("Not enough data to find recommendations for this movie.")
    else:
        st.markdown(f"<h2>Top 5 Matches for <span style='color:#e50914;'>{selected_movie}</span></h2>", unsafe_allow_html=True)
        
        cols = st.columns(5)
        for col_idx, col in enumerate(cols):
            if col_idx < len(recommendations):
                movie = recommendations.iloc[col_idx]
                
                title = movie['Title']
                year = movie['Year']
                rating = movie['Rating']
                source = movie['Source']
                    
                with col:
                    # Professional Typography Card without external images or iframes
                    card_html = f"""
                    <div class="movie-card">
                        <div class="typography-poster">
                            <div class="typography-title">{title}</div>
                        </div>
                        <div class="movie-info">
                            <div class="movie-rating">★ {rating} IMDB Rating</div>
                            <div style="font-weight:bold; color:white; font-size:1.1rem; margin-top:5px; margin-bottom:2px;">{title} ({year})</div>
                            <div class="movie-genres">{str(movie['Genres'])[:40]}...</div>
                            <div><span class="source-badge">{source} Dataset</span></div>
                        </div>
                    </div>
                    """
                    st.markdown(card_html, unsafe_allow_html=True)
