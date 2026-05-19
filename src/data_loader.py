import os
import requests
import zipfile
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def download_and_extract_data():
    dataset_url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    zip_path = os.path.join(data_dir, 'ml-latest-small.zip')
    extracted_dir = os.path.join(data_dir, 'ml-latest-small')
    
    # Check if data is already extracted
    if os.path.exists(extracted_dir) and os.path.exists(os.path.join(extracted_dir, 'movies.csv')):
        logging.info("Dataset already exists. Skipping download.")
        return
        
    logging.info("Downloading MovieLens dataset...")
    response = requests.get(dataset_url, stream=True)
    if response.status_code == 200:
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logging.info("Download completed.")
        
        logging.info("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        logging.info("Extraction completed.")
        
        # Clean up zip file
        os.remove(zip_path)
        logging.info("Cleaned up zip file.")
    else:
        logging.error(f"Failed to download dataset. HTTP Status Code: {response.status_code}")

if __name__ == "__main__":
    download_and_extract_data()
