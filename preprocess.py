import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Automatically download NLTK dependencies if not present
def download_nltk_resources():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK 'punkt' package...")
        nltk.download('punkt', quiet=True)
        
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        print("Downloading NLTK 'punkt_tab' package...")
        nltk.download('punkt_tab', quiet=True)
        
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading NLTK 'stopwords' package...")
        nltk.download('stopwords', quiet=True)

# Initialize resources
download_nltk_resources()
STOPWORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

def preprocess_text(text):
    """
    Cleans, tokenizes, filters stopwords, and stems input text.
    Also normalizes obfuscated words (leetspeak) and joins spaced-out letters.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Normalize common leetspeak substitutions (secret words)
    replacements = {
        '$': 's',
        '@': 'a',
        '0': 'o',
        '1': 'i',
        '3': 'e',
        '4': 'a',
        '5': 's',
        '!': 'i',
        '|': 'i',
        '+': 't'
    }
    text_normalized = text.lower()
    for char, replacement in replacements.items():
        text_normalized = text_normalized.replace(char, replacement)
        
    # 2. Join spaced-out single letters (e.g. "f r e e" -> "free")
    text_normalized = re.sub(r'\b([a-zA-Z])\s+(?=[a-zA-Z]\b)', r'\1', text_normalized)
    
    # 3. Remove remaining non-alphabetic characters
    text_cleaned = re.sub(r'[^a-zA-Z\s]', ' ', text_normalized)
    
    # 4. Tokenize text
    tokens = word_tokenize(text_cleaned)
    
    # 5. Remove stopwords and stem the remaining tokens
    cleaned_tokens = [STEMMER.stem(word) for word in tokens if word not in STOPWORDS]
    
    # 6. Re-assemble into a single space-separated string
    return " ".join(cleaned_tokens)

if __name__ == "__main__":
    # Test execution
    test_msg = "URGENT! You have won a 1-week free membership prize! Call 09061701461 now!"
    print("Original message:", test_msg)
    print("Preprocessed message:", preprocess_text(test_msg))
