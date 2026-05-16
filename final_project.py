import streamlit as st
from data_processor import MovieSimilarityEngine

# Premium Web Page Configuration
st.set_page_config(
    page_title="ScreenBuddy AI Agent",
    page_icon="🎬",
    layout="centered"
)

# Custom Premium CSS Injection for a Cinema/Streaming App vibe
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    * {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #090B0F;
    }
    .main-title {
        color: #E50914;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    .subtitle {
        color: #8C92AC;
        text-align: center;
        font-size: 1.1rem;
        margin-bottom: 2.5rem;
    }
    .movie-card {
        background: linear-gradient(145deg, #141822, #1a202c);
        padding: 1.8rem;
        border-radius: 12px;
        border-top: 4px solid #E50914;
        margin-bottom: 2rem;
        box-shadow: 0 8px 20px rgba(0,0,0,0.4);
        transition: transform 0.2s;
    }
    .movie-card:hover {
        transform: translateY(-3px);
    }
    .movie-title {
        color: #FFFFFF;
        font-size: 1.5rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .genre-tag {
        color: #E50914;
        font-weight: 600;
        font-size: 0.9rem;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }
    .description-text {
        color: #D1D5DB;
        font-size: 1rem;
        line-height: 1.5;
        margin-bottom: 1.2rem;
    }
    .badge-container {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 1rem;
    }
    .score-badge {
        background-color: #1E293B;
        color: #10B981;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-family: monospace;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid #10B981;
    }
    .cluster-badge {
        background-color: #2E1065;
        color: #C084FC;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid #C084FC;
    }
    .cross-container {
        background-color: #0F1319;
        padding: 1rem;
        border-radius: 8px;
        border-left: 3px solid #3B82F6;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)


# Cache the data loading so the 22k rows load instantly after the first boot
@st.cache_resource
def init_agent_engine():
    return MovieSimilarityEngine('final_master_catalog_with_clusters.csv')


try:
    engine = init_agent_engine()

    # UI Header Layout
    st.markdown("<div class='main-title'>ScreenBuddy AI</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>The Intelligent Big Data Content Agent • Driven by Hybrid Cosine Similarity</div>",
        unsafe_allow_html=True)

    # User Interactive Search Bar
    user_query = st.text_input(
        "Describe what you are looking for in free text:",
        placeholder="e.g., a futuristic space exploration mission, dark psychological thriller...",
        help="The agent will convert your text into a vector using Shingling and evaluate it against the catalog matrix."
    )

    if user_query:
        if len(user_query.strip()) < 3:
            st.warning("⚠️ Query is too short. Please type at least 3 characters for the vector space matching.")
        else:
            with st.spinner("🤖 Agent is processing vector similarities..."):
                recommendations = engine.get_recommendations(user_query, top_n=3)

            # --- Guardrail Execution: Algorithmic Failure / Outlier Threshold Rules ---
            if not recommendations or recommendations[0]['score'] < 0.05:
                st.markdown("""
                    <div style='background-color: #2D1A1A; padding: 1.5rem; border-radius: 8px; border-left: 5px solid #EF4444; margin-top: 1.5rem;'>
                        <h4 style='color: #FCA5A5; margin: 0;'>😔 Algorithmic Guardrail Triggered (No Matches)</h4>
                        <p style='color: #F87171; margin-top: 0.5rem; margin-bottom: 0;'>
                            The calculated similarity score fell below our validation threshold of 0.05. 
                            This means the query represents an outlier or invalid data context.
                            <br><br><b>💡 Try alternative keywords:</b> space, magic, love, battle, detective.
                        </p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("<h4 style='color: #F3F4F6; margin-top: 1.5rem;'>🍿 Top Intelligent Matches:</h4>",
                            unsafe_allow_html=True)

                # Loop and render each item beautifully using our custom CSS components
                for idx, rec in enumerate(recommendations, 1):
                    st.markdown(f"""
                        <div class="movie-card">
                            <div class="movie-title">{idx}. {rec['title']}</div>
                            <div class="genre-tag">🎭 {rec['genre']}</div>
                            <div class="description-text">{rec['description']}</div>
                            <div class="badge-container">
                                <span class="score-badge">📊 Cosine Match: {rec['score']:.4f}</span>
                                <span class="cluster-badge">💡 Cluster: {rec['cluster_name']}</span>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                    # Fetching cross-recommendations from the pre-calculated K-Means data
                    cross_movies = engine.get_cross_recommendations(rec['cluster_id'], exclude_title=rec['title'])
                    if cross_movies:
                        st.markdown(f"""
                            <div class="cross-container">
                                <span style="color: #60A5FA; font-size: 0.9rem; font-weight: 600;">✨ Pre-Calculated Cluster Enrichment:</span>
                                <span style="color: #9CA3AF; font-size: 0.9rem; font-style: italic;"><br>Other relevant titles found within this hidden cluster: <b>{', '.join(cross_movies)}</b></span>
                            </div>
                            <br>
                        """, unsafe_allow_html=True)

except FileNotFoundError:
    st.error("❌ **Master Database File Not Found!**")
    st.info(
        "Make sure that **'final_master_catalog_with_clusters.csv'** is saved in the exact same folder as these Python scripts.")
except Exception as e:
    st.error(f"❌ Core Engine Runtime Error: {e}")