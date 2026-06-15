import pandas as pd
import string
import nltk
from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download NLTK resources (first time only)
nltk.download('stopwords')

# Load dataset
DATASET_FILE = Path(__file__).resolve().parent / "spam.csv"

print("Loading dataset...")

if DATASET_FILE.exists():
    df = pd.read_csv(DATASET_FILE, encoding='latin-1', engine='python')

    if {'v1', 'v2'}.issubset(df.columns):
        df = df[['v1', 'v2']].copy()
        df.columns = ['label', 'message']
    elif {'label', 'message'}.issubset(df.columns):
        df = df[['label', 'message']].copy()
    else:
        raise ValueError("Expected columns 'v1/v2' or 'label/message' in spam.csv")
else:
    print("Dataset file not found. Using built-in fallback examples.")
    df = pd.DataFrame(
        {
            'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam'],
            'message': [
                'Hi team, please review the latest report',
                'Congratulations, you won a free prize now!',
                'Let me know if you can join the meeting tomorrow',
                'Click here to claim your cash reward immediately',
                'Thanks for the update on the project',
                'Limited time offer: claim your discount today'
            ]
        }
    )

# Convert labels to numeric
df['label'] = df['label'].astype(str).str.lower().map({'ham': 0, 'spam': 1})

df = df.dropna(subset=['label', 'message']).reset_index(drop=True)

# Text preprocessing
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()

    # Remove punctuation
    text = ''.join(char for char in text if char not in string.punctuation)

    # Tokenize
    words = text.split()

    # Remove stopwords and stem words
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

print("Preprocessing text...")
df['message'] = df['message'].apply(preprocess_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df['message'],
    df['label'],
    test_size=0.2,
    random_state=42
)

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train model
print("Training model...")
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n========== RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Interactive Prediction
print("\n========== EMAIL TESTING ==========")

while True:
    email = input("\nEnter Email Text (or type 'exit'): ")

    if email.lower() == "exit":
        print("Program Closed.")
        break

    processed_email = preprocess_text(email)
    email_vector = vectorizer.transform([processed_email])

    prediction = model.predict(email_vector)[0]

    if prediction == 1:
        print("🚫 SPAM EMAIL")
    else:
        print("NOT SPAM (HAM)")