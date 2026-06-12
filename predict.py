import os
import sys
import pickle
from preprocess import preprocess_text

def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model.pkl")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}.")
        print("Please run 'python train.py' to train the model first.")
        sys.exit(1)
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def classify_message(model, text):
    # Preprocess text using the exact same pipeline used in training
    cleaned_text = preprocess_text(text)
    
    # Run prediction (expects a list/array of inputs)
    prediction = model.predict([cleaned_text])[0]
    probabilities = model.predict_proba([cleaned_text])[0]
    
    label = "SPAM" if prediction == 1 else "LEGITIMATE"
    spam_prob = probabilities[1] * 100
    legit_prob = probabilities[0] * 100
    
    print("-" * 60)
    print(f"Original Text: {text}")
    print(f"Cleaned Text : {cleaned_text}")
    print(f"Prediction   : {label}")
    print(f"Confidence   : Spam: {spam_prob:.2f}%, Legitimate: {legit_prob:.2f}%")
    print("-" * 60)

def main():
    model = load_model()
    
    # Check if text was passed as command-line arguments
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        classify_message(model, text)
    else:
        # Launch interactive input loop
        print("Spam Classifier running in interactive mode.")
        print("Type 'exit' or 'quit' to terminate the session.\n")
        while True:
            try:
                user_input = input("Enter message to classify: ").strip()
                if user_input.lower() in ['exit', 'quit']:
                    print("Exiting...")
                    break
                if not user_input:
                    continue
                classify_message(model, user_input)
            except KeyboardInterrupt:
                print("\nExiting...")
                break

if __name__ == "__main__":
    main()
