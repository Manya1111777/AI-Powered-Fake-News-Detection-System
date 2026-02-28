# AI-Powered-Fake-News-Detection-System
Project Overview

The Fake News Detection System is a Machine Learning-based web application that classifies news articles as Real or Fake using Natural Language Processing (NLP) techniques.

The system analyzes textual patterns in news content using TF-IDF vectorization and applies a Logistic Regression classifier to determine authenticity. It also provides a confidence score and validates minimum input length for reliable prediction.

This project demonstrates the practical application of supervised learning in combating digital misinformation.

🎯 Features

📝 Text-based news classification (Real / Fake)

📊 Confidence score display

📈 Prediction progress bar

⚠ Minimum 20-word validation for reliable results

🧠 TF-IDF based feature extraction

🤖 Logistic Regression classifier

🌐 Interactive web interface using Streamlit

🎨 Professional UI with gradient design
Tech Stack

Programming Language: Python

Libraries Used:

Pandas

NumPy

Scikit-learn

Streamlit

Matplotlib

📂 Dataset

Dataset sourced from Kaggle:

Fake.csv

True.csv

Total records: ~40,000+ news articles

Each article contains:

Title

Text

Subject

Date

The model was trained on the text content field.

⚙ How It Works

User inputs a news article.

Text is cleaned and preprocessed.

TF-IDF converts text into numerical features.

Logistic Regression model predicts:

✅ Real

❌ Fake

Confidence score is displayed.

🧠** Algorithm Used**
Logistic Regression

Chosen because:

Suitable for binary classification

Performs well with high-dimensional text data

Provides probability-based confidence scores

Efficient and interpretable
