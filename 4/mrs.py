# sentiment_analysis.py

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Download stopwords
nltk.download('stopwords')

# Step 1: Sample product reviews dataset (positive = 1, negative = 0)
print("📥 Creating sample dataset...")
data = {
    'review': [
        "This product is amazing! Loved it.",
        "Worst purchase I've ever made.",
        "Very satisfied with the quality.",
        "Terrible experience. Do not buy!",
        "Exceeded my expectations. Highly recommend.",
        "Not worth the money.",
        "I’m happy with this product.",
        "It broke after a week. Disappointed.",
        "Fantastic build and easy to use.",
        "Poor performance. Waste of money."
    ],
    'sentiment': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Positive, 0 = Negative
}
df = pd.DataFrame(data)

# Step 2: Preprocessing function
print("🧼 Cleaning text...")
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = [stemmer.stem(word) for word in text.split() if word not in stop_words]
    return ' '.join(words)

df['cleaned_review'] = df['review'].apply(preprocess)

# Step 3: TF-IDF Vectorization
print("📊 Extracting features...")
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df['cleaned_review']).toarray()
y = df['sentiment'].values

# Step 4: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train Classifier
print("🤖 Training Logistic Regression model...")
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 6: Predict and Evaluate
y_pred = model.predict(X_test)

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))

# Step 7: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()