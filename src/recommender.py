import os
import pickle
import pandas as pd
import numpy as np

class MovieRecommender:
    def __init__(self):
        self.models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.movies = None
        self.cosine_sim = None
        self._load_models()

    def _load_models(self):
        """Loads serialized models and data from disk."""
        try:
            with open(os.path.join(self.models_dir, 'movies.pkl'), 'rb') as f:
                self.movies = pickle.load(f)
            with open(os.path.join(self.models_dir, 'cosine_sim.pkl'), 'rb') as f:
                self.cosine_sim = pickle.load(f)
        except FileNotFoundError:
            raise Exception("Models not found. Please run 'python src/train_model.py' first.")

    def get_recommendations(self, movie_title, top_n=5):
        """Returns recommendations based on content similarity and explanations."""
        try:
            # Get the index of the exact movie title
            idx = self.movies[self.movies['Title'] == movie_title].index[0]
            
            # Compute similarity scores
            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            
            # Get top N, avoiding self
            sim_scores = sim_scores[1:top_n+1]
            
            movie_indices = [i[0] for i in sim_scores]
            recs = self.movies.iloc[movie_indices].copy()
            recs['explanation'] = "Similar Genre & Plot to " + movie_title
            recs['type'] = 'Hybrid Content'
            return recs
        except IndexError:
            return pd.DataFrame()

if __name__ == "__main__":
    recommender = MovieRecommender()
    print("Models loaded successfully!")
    test_movie = "Bahubali: The Beginning"
    if test_movie in recommender.movies['Title'].values:
        recs = recommender.get_recommendations(test_movie)
        print(recs[['Title', 'type', 'explanation']])
