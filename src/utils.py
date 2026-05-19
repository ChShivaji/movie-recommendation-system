import requests
import urllib.parse
import numpy as np

def fetch_movie_details(movie_title, api_key="8265bd1679663a7ea12ac168da84d2e8"):
    """
    Fetches movie details (poster, overview, rating) from TMDB API using a text search for movie_title.
    """
    encoded_title = urllib.parse.quote(movie_title.split('(')[0].strip()) # Remove year in parenthesis if present
    url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={encoded_title}&language=en-US&page=1&include_adult=false"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data['results']:
                # Get the top search result
                movie_data = data['results'][0]
                poster_path = movie_data.get('poster_path')
                full_path = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else "https://via.placeholder.com/500x750?text=No+Poster+Available"
                
                return {
                    "poster_url": full_path,
                    "overview": movie_data.get('overview', 'No description available.'),
                    "rating": str(movie_data.get('vote_average', 'N/A'))
                }
    except Exception as e:
        print(f"Error fetching TMDB data: {e}")
        
    return {
        "poster_url": "https://via.placeholder.com/500x750?text=No+Poster+Available",
        "overview": "No description available.",
        "rating": "N/A"
    }

def evaluate_model(true_ratings, predicted_ratings):
    """Placeholder since collaborative filtering is not used."""
    pass
