# SMS Spam & Abuse Classifier

An end-to-end Machine Learning and Natural Language Processing (NLP) pipeline designed to classify short text messages as **Spam** or **Legitimate**. 

Built with **Python**, **Scikit-Learn**, **NLTK**, and **Pandas**, this project utilizes custom regex text normalization, leetspeak resolution, TF-IDF vectorization (with unigram & bigram features), and a calibrated Support Vector Classifier (LinearSVC).

---

## 🚀 Key Features

*   **Robust Text Normalization (`preprocess.py`)**:
    *   **Leetspeak & Obfuscation Decoder**: Automatically translates characters commonly used to bypass spam filters (e.g., `c@sh` $\rightarrow$ `cash`, `cl1ck` $\rightarrow$ `click`, `pr1ze` $\rightarrow$ `prize`).
    *   **Spaced-out Word Reconstruction**: Merges letters separated by whitespace (e.g., `f r e e` $\rightarrow$ `free`, `p r i z e` $\rightarrow$ `prize`).
    *   **Porter Stemming & Stopword Removal**: Standardizes word representations to improve classifier generalization.
*   **Support Vector Classifier with Calibration**:
    *   Uses a **Linear Support Vector Machine (LinearSVC)**, which is highly effective for high-dimensional, sparse text vectors.
    *   Features a **Calibrated Probability Layer** (`CalibratedClassifierCV`) to output confidence percentages (e.g., `Spam: 94.63%`) instead of just binary decisions.
    *   Utilizes **balanced class weights** to counter dataset label imbalances.
*   **Bilingual & Modern Support**:
    *   Trained on an augmented version of the UCI SMS Spam Collection dataset, with custom examples added to detect modern spam trends (e.g., delivery tracking scams, crypto platforms, and Hinglish/Telugu-English code-switched spam).
*   **Interactive Inference Engine (`predict.py`)**:
    *   Features both command-line arguments and an interactive loop for real-time text testing.

---

## 📊 Performance Metrics

*   **Accuracy Score**: **98.66%**
*   **Spam Recall**: **98.01%** (Detects 98.01% of all spam messages)
*   **Precision (Legitimate)**: **1.00**
*   **F1-Score (Spam)**: **0.95**

---

## 🛠️ Project Structure

```text
├── data/                  # Excluded from git (downloaded via download_data.py)
├── .gitignore             # Standard Python git exclusions
├── download_data.py       # Downloads & extracts dataset programmatically
├── preprocess.py          # Custom NLP preprocessing functions
├── train.py               # Splitting, pipeline vectorization, training & evaluation
├── predict.py             # Inference script for testing custom text
└── requirements.txt       # Dependencies listing
```

---

## 💻 Getting Started

### 1. Clone & Set Up Directory
```bash
git clone <your-github-repo-url>
cd <repo-folder-name>
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Retrieve the Dataset
Run the download utility to fetch the SMS Spam Collection dataset from the UCI Machine Learning Repository (which will automatically unzip, place the data in a local `/data` directory, and normalize the labels):
```bash
python download_data.py
```

### 4. Train the Pipeline
Run the training script to split the dataset, build the vectorization pipeline, train the calibrated linear SVM, and save the serialized model as `model.pkl`:
```bash
python train.py
```

### 5. Run Live Inference
You can classify individual messages directly from the terminal:
```bash
python predict.py "URGENT! Call 09061701461 now to claim your free cash prize!"
```
Or launch the script without arguments to enter an interactive loop:
```bash
python predict.py
```
