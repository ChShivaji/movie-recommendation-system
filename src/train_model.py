import os
import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def get_models_dir():
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    return models_dir

def train_and_save_models():
    print("Loading datasets...")
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    ml_path = os.path.join(base_dir, 'ml-latest-small', 'movies.csv')
    telugu_path = os.path.join(base_dir, 'telugu_dataset', 'TeluguMovies_dataset.csv')
    
    # 1. Load MovieLens
    ml_movies = pd.read_csv(ml_path)
    ml_movies['Title'] = ml_movies['title'].str.extract(r'^(.*?)(?:\s\(.*\))?$')[0].str.strip()
    ml_movies['Year'] = ml_movies['title'].str.extract(r'\((\d{4})\)')[0]
    ml_movies['Genres'] = ml_movies['genres'].str.replace('|', ' ')
    ml_movies['Overview'] = ''
    ml_movies['Rating'] = 'N/A'
    ml_movies['Source'] = 'MovieLens'
    ml_movies = ml_movies[['Title', 'Year', 'Genres', 'Overview', 'Rating', 'Source']]
    
    # 2. Load Telugu Dataset
    telugu_movies = pd.read_csv(telugu_path)
    telugu_movies['Title'] = telugu_movies['Movie'].fillna('Unknown')
    telugu_movies['Year'] = telugu_movies['Year'].astype(str).str.replace('.0', '', regex=False)
    telugu_movies['Genres'] = telugu_movies['Genre'].fillna('')
    telugu_movies['Overview'] = telugu_movies['Overview'].fillna('')
    telugu_movies['Rating'] = telugu_movies['Rating'].astype(str)
    telugu_movies['Source'] = 'Tollywood'
    telugu_movies = telugu_movies[['Title', 'Year', 'Genres', 'Overview', 'Rating', 'Source']]
    
    # 3. Combine Datasets
    print("Combining datasets...")
    combined_movies = pd.concat([telugu_movies, ml_movies], ignore_index=True)
    
    # Drop duplicates by Title
    combined_movies = combined_movies.drop_duplicates(subset=['Title'], keep='first').reset_index(drop=True)
    
    print(f"Total movies after combination: {len(combined_movies)}")
    
    # Preprocess
    print("Preprocessing content features...")
    combined_movies['combined_features'] = combined_movies['Genres'] + " " + combined_movies['Overview']
    
    print("Building Content-Based Model (TF-IDF)...")
    tfidf = TfidfVectorizer(stop_words='english', max_features=10000)
    tfidf_matrix = tfidf.fit_transform(combined_movies['combined_features'])
    
    print("Calculating Cosine Similarity...")
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # 3. Save Models and Data
    print("Saving models to disk...")
    models_dir = get_models_dir()
    
    # Save the dataframe
    with open(os.path.join(models_dir, 'movies.pkl'), 'wb') as f:
        pickle.dump(combined_movies, f)
        
    # Save cosine similarity as float32 to save space and speed up loading
    with open(os.path.join(models_dir, 'cosine_sim.pkl'), 'wb') as f:
        pickle.dump(cosine_sim.astype(np.float32), f)

    print("Training complete! Combined Models saved successfully.")

if __name__ == "__main__":
    train_and_save_models()
