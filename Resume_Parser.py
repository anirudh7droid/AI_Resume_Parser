import pandas as pd
import numpy as np
import nltk
import re
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA


nltk.download('stopwords')


df = pd.read_csv("Resume.csv")


df["Resume"] = df["Resume"].astype(str)


stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    tokens = text.split()   

    filtered_words = [
        word for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(filtered_words)


df["clean_resume"] = df["Resume"].apply(preprocess_text)


tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean_resume"])


wcss = []

K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(K_range, wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.show()


kmeans = KMeans(n_clusters=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)


pca = PCA(n_components=2)


X_sample = X[:1000].toarray()
clusters_sample = df["Cluster"][:1000]

X_pca = pca.fit_transform(X_sample)

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters_sample)
plt.title("PCA Visualization of Resume Clusters")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()


def match_resume(job_description):
    job_description = preprocess_text(job_description)
    job_vector = tfidf.transform([job_description])

    similarity = cosine_similarity(job_vector, X)[0]

    
    df["Score"] = (similarity / similarity.max()) * 10

    
    top = df.sort_values(by="Score", ascending=False)
    top = top.drop_duplicates(subset=["Category"])

    return top.head(5)


job_description = """
Looking for a Python developer with machine learning,
data analysis, NLP, pandas and scikit-learn experience
"""


result = match_resume(job_description)

print("\n🔥 Top Candidates:\n")
print(result[["Category", "Score"]])


df.to_csv("output/results.csv", index=False)
