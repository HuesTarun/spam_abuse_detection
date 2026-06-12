import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocess import preprocess_text

def train_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "SMSSpamCollection")
    model_path = os.path.join(base_dir, "model.pkl")
    
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}.")
        print("Please run 'python download_data.py' first to download the dataset.")
        return
        
    print("Loading dataset...")
    # Load dataset (tab-separated, columns are label and message)
    df = pd.read_csv(data_path, sep='\t', names=['label', 'message'])
    print(f"Dataset loaded. Total records: {len(df)}")
    print(df['label'].value_counts())
    
    print("\nPreprocessing text data (this may take a few seconds)...")
    df['cleaned_message'] = df['message'].apply(preprocess_text)
    
    # Map label text to binary numbers: legit -> 0, spam -> 1
    df['label_num'] = df['label'].map({'legit': 0, 'spam': 1})
    
    # Split dataset (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_message'], 
        df['label_num'], 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
    
    # Construct standard Scikit-Learn Pipeline
    print("\nTraining Calibrated Support Vector Classifier (LinearSVC) model using TF-IDF...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ('clf', CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42)))
    ])
    
    pipeline.fit(X_train, y_train)
    print("Training complete.")
    
    # Evaluation
    print("\nEvaluating model performance...")
    y_pred = pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Spam']))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the trained pipeline
    print(f"\nSaving trained model pipeline to {model_path}...")
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print("Model saved successfully!")

if __name__ == "__main__":
    train_model()
