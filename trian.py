import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Sample dataset
data = {
    "resume": [
        "Python machine learning data analysis",
        "Sales marketing communication",
        "Deep learning NLP AI",
        "Customer support technical help"
    ],
    "label": ["Shortlisted", "Rejected", "Shortlisted", "Rejected"]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["resume"])

model = LogisticRegression()
model.fit(X, df["label"])

pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("Model Saved Successfully")