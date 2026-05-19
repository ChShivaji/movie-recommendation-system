# Cinematch: Netflix-Style Hybrid Movie Recommendation System

![Cinematch UI](https://via.placeholder.com/1200x600?text=Cinematch+Netflix+UI)

A complete, professional, portfolio-ready Netflix-style Hybrid Movie Recommendation System built with Python, Pandas, Scikit-learn, and Streamlit. This project leverages both Content-Based Filtering (using TF-IDF on genres) and Collaborative Filtering (using SVD on user ratings) to provide highly accurate, diverse, and explainable movie recommendations. 

The application is integrated with the **TMDB API** to fetch high-quality movie posters dynamically, presented in a sleek, dark-themed, glassmorphic Streamlit interface.

## 🚀 Features

*   **Hybrid Recommendation Engine**: Combines Content-Based (item similarity) and Collaborative (user behavior) models.
*   **Explainable AI (XAI)**: Provides users with clear explanations of *why* a movie was recommended.
*   **TMDB API Integration**: Dynamically fetches movie posters, overviews, and global ratings.
*   **Netflix-Style UI**: A premium Streamlit interface featuring dark mode, custom CSS, interactive hover-cards, and smooth loading animations.
*   **Model Serialization**: Pre-trains and saves models using `pickle` for lightning-fast application startup.
*   **Evaluation Metrics**: Includes RMSE and MAE calculations for the collaborative filtering algorithm.

## 📁 Project Structure

```
movie_recommendation_system/
├── app.py                # Main Streamlit application
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
├── data/
│   └── ml-latest-small/  # MovieLens Dataset (movies.csv, ratings.csv, links.csv)
├── models/               # Pickled machine learning models
└── src/
    ├── data_loader.py    # Script to download the dataset
    ├── train_model.py    # Data preprocessing, training, and serialization pipeline
    ├── recommender.py    # Recommendation logic and inference class
    └── utils.py          # Helper functions (TMDB API, evaluation metrics)
```

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/cinematch.git
   cd cinematch
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the Dataset:**
   Run the data loader script to fetch the `ml-latest-small` dataset from GroupLens.
   ```bash
   python src/data_loader.py
   ```

4. **Train the Models:**
   Process the data, build the TF-IDF and SVD matrices, calculate metrics, and serialize the models to the `models/` directory.
   ```bash
   python src/train_model.py
   ```

5. **Run the Application:**
   Launch the Netflix-style web app.
   ```bash
   streamlit run app.py
   ```

## 🔑 TMDB API Key

To see the movie posters, you will need a free TMDB API Key.
1. Create an account at [The Movie Database (TMDB)](https://www.themoviedb.org/).
2. Navigate to your Account Settings -> API.
3. Generate a new API Key (v3 auth).
4. Paste the key into the sidebar of the running Streamlit application.

## 🧠 Algorithms Used

*   **Content-Based Filtering**: We use Scikit-Learn's `TfidfVectorizer` to convert movie genres into a sparse matrix, then calculate the `cosine_similarity` between movies.
*   **Collaborative Filtering**: We construct a User-Item rating matrix and apply Matrix Factorization using `TruncatedSVD`. This reduces dimensionality and uncovers latent features (hidden patterns) in user behavior, allowing us to predict similarities between movies based on user voting history.

## 📊 Evaluation

The collaborative filtering model is evaluated using:
*   **RMSE (Root Mean Square Error)**: Measures the average magnitude of the error.
*   **MAE (Mean Absolute Error)**: Measures the average absolute magnitude of the error.

These metrics are calculated automatically during `train_model.py` and displayed in the application sidebar.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome!

## 📝 License
This project is [MIT](https://choosealicense.com/licenses/mit/) licensed.
