import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ---------------------------------------------------------
# 1. Create a Sample Amazon Product Reviews Dataset
#    (1 = Positive, 0 = Negative)
# ---------------------------------------------------------
reviews_data = [
    ("Absolutely love this product! Works beyond expectations.", 1),
    ("Terrible quality, broke after just two days of use.", 0),
    ("Fast delivery and amazing packaging. Very satisfied!", 1),
    ("Waste of money. Do not buy this cheap item.", 0),
    ("Sound quality is crystal clear and battery lasts all day.", 1),
    ("Customer service was unhelpful and product arrived damaged.", 0),
    ("Best purchase I have made this year. Highly recommend!", 1),
    ("Not as described in the pictures. Very disappointed.", 0),
    ("Super easy to set up and performs smoothly.", 1),
    ("Stopped working within a week. Total garbage.", 0),
    ("Great value for the price, feels very durable.", 1),
    ("Worst experience ever, returning this immediately.", 0),
    ("Build quality is solid and design looks premium.", 1),
    ("Overpriced and lags constantly. Horrible product.", 0),
    ("Exceeded my expectations! Will definitely buy again.", 1),
    ("Defective piece delivered. Completely useless.", 0),
    ("Very comfortable and lightweight for daily use.", 1),
    ("Poor battery life and takes forever to charge.", 0),
    ("Five stars! Everything works flawlessly.", 1),
    ("Fake product, smells awful and feels flimsy.", 0),
    ("I am really happy with this order, totally worth it.", 1),
    ("Very bad experience, would give zero stars if I could.", 0),
    ("Works like a charm and arrived earlier than expected.", 1),
    ("Cheap plastic material, definitely not durable.", 0),
    ("Impressive performance and sleek look.", 1),
    ("Disappointed with the quality, not worth the hype.", 0),
    ("Awesome gadget, my family loves using it!", 1),
    ("Buttons got stuck on day one. Really frustrating.", 0),
    ("Good product with neat finishing and fast shipping.", 1),
    ("Completely broken inside the box. Terrible seller.", 0),
]

df = pd.DataFrame(reviews_data, columns=['review', 'sentiment'])
df.to_csv('amazon_reviews.csv', index=False)

# ---------------------------------------------------------
# 2. Text Cleaning Function
# ---------------------------------------------------------
def clean_text(text):
    text = str(text).lower()                       # Lowercase
    text = re.sub(r'[^a-z\s]', '', text)           # Remove punctuation & numbers
    text = re.sub(r'\s+', ' ', text).strip()       # Remove extra spaces
    return text

df['cleaned_review'] = df['review'].apply(clean_text)

# ---------------------------------------------------------
# 3. Train / Test Split & Feature Extraction (TF-IDF)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_review'],
    df['sentiment'],
    test_size=0.25,
    random_state=42,
    stratify=df['sentiment']
)

vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------------------------------------------------
# 4. Train Classification Model (Logistic Regression)
# ---------------------------------------------------------
model = LogisticRegression(random_state=42)
model.fit(X_train_tfidf, y_train)

# ---------------------------------------------------------
# 5. Evaluate Model (Accuracy & F1-Score)
# ---------------------------------------------------------
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=" * 55)
print("      AMAZON REVIEW SENTIMENT ANALYSIS RESULTS")
print("=" * 55)
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"F1-Score : {f1:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# ---------------------------------------------------------
# 6. Predict Sentiment on New Reviews
# ---------------------------------------------------------
def predict_sentiment(new_review):
    cleaned = clean_text(new_review)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][pred]
    label = "Positive" if pred == 1 else "Negative"
    return label, prob

sample_new_reviews = [
    "Amazing quality and super fast shipping, loved it!",
    "The item broke quickly and customer support was awful.",
    "Totally worth the price, very happy with this purchase."
]

print("=" * 55)
print("           PREDICTIONS ON NEW REVIEWS")
print("=" * 55)
for rev in sample_new_reviews:
    label, confidence = predict_sentiment(rev)
    print(f"Review     : {rev}")
    print(f"Prediction : {label} (Confidence: {confidence * 100:.1f}%)\n")