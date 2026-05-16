import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieSimilarityEngine:
    def __init__(self, file_path):
        # Load the complete master catalog with the pre-calculated clusters
        self.df = pd.read_csv(file_path)

        # Handle missing values to avoid vectorization crashes
        self.df['description'] = self.df['description'].fillna('')
        self.df['genre_1'] = self.df['genre_1'].fillna('')
        self.df['cluster_name'] = self.df['cluster_name'].fillna('General Content')

        # Build the Hybrid Metadata string (Text Description + Structured Anchors)
        self.df['metadata'] = self.df['description'] + " " + self.df['genre_1'] + " " + self.df['cluster_name']

        # Initialize the TF-IDF Vectorizer with Word Bigrams (Shingling length = 2)
        self.vectorizer = TfidfVectorizer(ngram_range=(2, 2), stop_words='english', max_features=2000)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['metadata'])

    def get_recommendations(self, user_query, top_n=3):
        """Calculates cosine similarity and returns the top matched titles"""
        query_vector = self.vectorizer.transform([user_query])
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        top_indices = similarity_scores.argsort()[::-1]

        results = []
        seen_titles = set()

        for idx in top_indices:
            title = self.df.iloc[idx]['title']
            if title.lower() not in seen_titles:
                seen_titles.add(title.lower())
                results.append({
                    'title': title,
                    'description': self.df.iloc[idx]['description'],
                    'genre': self.df.iloc[idx]['genre_1'],
                    'cluster_id': int(self.df.iloc[idx]['cluster_kmeans']),
                    'cluster_name': self.df.iloc[idx]['cluster_name'],
                    'score': float(similarity_scores[idx])
                })
            if len(results) >= top_n:
                break

        return results

    def get_cross_recommendations(self, current_cluster_id, exclude_title, num_rec=2):
        """Fetches cross-recommendations dynamically from the pre-calculated clusters (Data Enrichment)"""
        cluster_pool = self.df[
            (self.df['cluster_kmeans'] == current_cluster_id) &
            (self.df['title'].str.lower() != exclude_title.lower())
            ]

        if cluster_pool.empty:
            return []

        sampled = cluster_pool.sample(min(num_rec, len(cluster_pool)))
        return sampled['title'].tolist()