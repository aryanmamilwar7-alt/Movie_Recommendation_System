# Movie Recommendation System

A Machine Learning-based Movie Recommendation System developed using Python, Streamlit, Pandas, and Scikit-learn. This project recommends similar movies and compares different machine learning algorithms based on their performance.

## Features

- Movie recommendations based on similarity.
- K-Nearest Neighbors (KNN) Classification.
- Naive Bayes Classification.
- Decision Tree Classification.
- K-Means Clustering.
- Model performance evaluation.
- Accuracy, Precision, Recall, and F1 Score comparison.
- Interactive web application using Streamlit.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- TF-IDF Vectorization

## Project Screenshots

### Home Page and Performance Overview

![Home and Performance](screenshots/home-and-performance.png)

### Movie Recommendations

![Movie Recommendations](screenshots/movie-recommendations.png)

### Model Evaluation

![Model Evaluation](screenshots/model-evaluation.png)

## Model Performance

| Algorithm | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| KNN | 70% | 72% | 70% | 68% |
| Naive Bayes | 91% | 88% | 91% | 89% |
| Decision Tree | 91% | 91% | 91% | 90% |

*Results shown are from the displayed application run.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd Movie_Recommendation_System
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Project Structure

```text
Movie_Recommendation_System/
│
├── app.py
├── movies.csv
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── home-and-performance.png
    ├── movie-recommendations.png
    └── model-evaluation.png
```

## Project Objective

The main objective of this project is to develop an interactive movie recommendation application using machine learning techniques and understand how different algorithms can be applied to movie genre classification and recommendation.

## Developed By

Aryan Mamilwar

Information Technology Student
