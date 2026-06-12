import os
import requests
import zipfile
import io

def download_and_extract():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    
    print(f"Creating directory: {data_dir}")
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"Downloading dataset from {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        print("Download complete. Extracting files...")
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(data_dir)
            
        print("Post-processing: Renaming dataset labels from 'ham' to 'legit'...")
        dataset_path = os.path.join(data_dir, "SMSSpamCollection")
        if os.path.exists(dataset_path):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                content = f.read()
            content = content.replace("ham\t", "legit\t")
            with open(dataset_path, 'w', encoding='utf-8') as f:
                f.write(content)
                
        print(f"Dataset extracted and processed successfully to: {data_dir}")
        print("Files in data folder:", os.listdir(data_dir))
    except Exception as e:
        print(f"Error downloading or extracting dataset: {e}")

if __name__ == "__main__":
    download_and_extract()
