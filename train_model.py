import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from joblib import dump, load
from collections import Counter

# 1. Load dataset
df = pd.read_csv("C:/Flask/sentiment_analysis/data/reviews.csv")
print(" Data loaded successfully!")
print(df.head())

# 2. Text cleaning & simple analysis
df["review"] = df["review"].str.lower()  # Lowercasing
df["review_length"] = df["review"].apply(lambda x: len(x.split()))

# Word frequency
all_words = " ".join(df["review"]).split()
word_freq = Counter(all_words).most_common(10)
print("\n Top 10 frequent words:", word_freq)
print("\n Average review length (in words):", df["review_length"].mean())

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["sentiment"], test_size=0.2, random_state=42)

# 4. Create and train model
model = make_pipeline(CountVectorizer(stop_words='english'), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

# 5. Evaluate accuracy
accuracy = model.score(X_test, y_test)
print(f"\n Model trained successfully! Accuracy: {accuracy:.2f}")

# 6. Save model
dump(model, "sentiment_model.joblib")
print("\n Model saved as sentiment_model.joblib")

# Load the model
model = load("sentiment_model.joblib")

# Example reviews
reviews = ["I love this!", "This is terrible."]

# Make predictions
predictions = model.predict(reviews)

# Print results
print(predictions)
