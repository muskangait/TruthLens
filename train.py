import pandas as pd
import nltk
import string
import pickle

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Download stopwords (run once)
nltk.download('stopwords')

# Load stopwords once
stop_words = set(stopwords.words('english'))

# Load datasets
data1 = pd.read_csv(r"C:\Users\muska\OneDrive\Desktop\newsdataset\fa.csv")

data2 = pd.read_csv(r"C:\Users\muska\OneDrive\Desktop\newsdataset\re.csv")

# Add labels
data1['label'] = 0
data2['label'] = 1

# Merge datasets
data = pd.concat([data1, data2], ignore_index=True)

# Preprocessing
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Apply preprocessing
data['text'] = data['text'].apply(clean_text)

# Features & labels
X = data['text']
y = data['label']

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("\nOP: Model Accuracy =", accuracy_score(y_test, y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("OP: Model saved successfully ✅")

# -------- Sample Input/Output --------
sample = "Breaking: Government announces new policy"
print("\nIP (Sample):", sample)

sample_clean = clean_text(sample)
sample_vec = vectorizer.transform([sample_clean])
sample_result = model.predict(sample_vec)

print("OP (Sample):", "Real News" if sample_result[0] == 1 else "Fake News")

# -------- User Input --------
print("\n--- Fake News Detection ---")

while True:
    news = input("\nIP: Enter news text (or type 'exit'): ")

    if news.lower() == "exit":
        print("OP: Exiting... 👋")
        break

    news_clean = clean_text(news)
    news_vec = vectorizer.transform([news_clean])
    result = model.predict(news_vec)

    print("OP:", "Real News ✅" if result[0] == 1 else "Fake News ❌")