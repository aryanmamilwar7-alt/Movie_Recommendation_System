
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Title
st.title("Movie Recommendation System")
st.write("Using Four Machine Learning Algorithms")

# Load Dataset
df = pd.read_csv("movies.csv")

df = df.dropna(subset=["title", "genres"])
df = df.drop_duplicates(subset=["movieId"])
df = df.reset_index(drop=True)

# Prepare Data
df["features"] = df["title"] + " " + df["genres"].str.replace("|", " ", regex=False)
df["main_genre"] = df["genres"].str.split("|").str[0]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["features"])

genre_vectorizer = TfidfVectorizer()
G = genre_vectorizer.fit_transform(df["genres"])

# 1. KNN Classification
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, df["main_genre"])

# 2. Naive Bayes Classification
nb = MultinomialNB()
nb.fit(G, df["main_genre"])

# 3. Decision Tree Classification
tree = DecisionTreeClassifier(max_depth=5, random_state=42)
tree.fit(G, df["main_genre"])

# 4. K-Means Clustering
k = min(5, len(df))

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(G)

# Predictions
actual = df["main_genre"]

knn_pred = knn.predict(X)
nb_pred = nb.predict(G)
tree_pred = tree.predict(G)

# Evaluation Function
def evaluate(actual, predicted):

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        average="weighted",
        zero_division=0
    )

    return accuracy, precision, recall, f1


# Calculate Scores
knn_scores = evaluate(actual, knn_pred)
nb_scores = evaluate(actual, nb_pred)
tree_scores = evaluate(actual, tree_pred)

# Performance Table
results = pd.DataFrame({

    "Algorithm": ["KNN", "Naive Bayes", "Decision Tree"],

    "Accuracy": [
        knn_scores[0],
        nb_scores[0],
        tree_scores[0]
    ],

    "Precision": [
        knn_scores[1],
        nb_scores[1],
        tree_scores[1]
    ],

    "Recall": [
        knn_scores[2],
        nb_scores[2],
        tree_scores[2]
    ],

    "F1 Score": [
        knn_scores[3],
        nb_scores[3],
        tree_scores[3]
    ]

})

# Display Performance Table
st.subheader("Model Performance Evaluation")

st.dataframe(
    results.style.format({
        "Accuracy": "{:.2f}",
        "Precision": "{:.2f}",
        "Recall": "{:.2f}",
        "F1 Score": "{:.2f}"
    }),
    use_container_width=True
)

# ONE Combined Graph
st.subheader("Performance Comparison Graph")

graph = results.set_index("Algorithm")

st.bar_chart(graph)


# Movie Recommendation
st.subheader("Recommend Similar Movies")

movie = st.selectbox(
    "Choose a movie",
    df["title"].tolist()
)

if st.button("Recommend"):

    index = df.index[df["title"] == movie][0]

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    model.fit(X)

    distances, indices = model.kneighbors(
        X[index],
        n_neighbors=min(6, len(df))
    )

    st.write("Recommended Movies:")

    for i in indices[0]:

        if i != index:

            st.write(
                df.iloc[i]["title"],
                "-",
                df.iloc[i]["genres"]
            )

    st.write("Main Genre:", df.iloc[index]["main_genre"])

    st.write("K-Means Cluster:", df.iloc[index]["cluster"])

    st.write(
        "KNN Predicted Genre:",
        knn.predict(X[index])[0]
    )

    st.write(
        "Naive Bayes Predicted Genre:",
        nb.predict(G[index])[0]
    )

    st.write(
        "Decision Tree Predicted Genre:",
        tree.predict(G[index])[0]
    )
