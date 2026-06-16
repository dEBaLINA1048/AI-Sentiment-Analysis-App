# 🚀 AI Sentiment Analysis Web Application

A machine learning-powered web application that analyzes user-entered text and predicts whether the sentiment is **Positive** or **Negative** in real time.

Built using **Python**, **Scikit-learn**, and **Streamlit**, and trained on the **Sentiment140 dataset** containing millions of social media posts.

---

## 📌 Project Overview

This project implements an end-to-end Natural Language Processing (NLP) workflow:

* Data preprocessing and cleaning
* Text vectorization using TF-IDF
* Sentiment classification using Logistic Regression
* Interactive web interface using Streamlit
* Real-time sentiment prediction with confidence scores

The application enables users to enter text and instantly receive sentiment predictions along with model confidence.

---

## 🛠️ Tech Stack

| Technology          | Purpose                   |
| ------------------- | ------------------------- |
| Python              | Core Programming Language |
| Pandas              | Data Processing           |
| Scikit-learn        | Machine Learning          |
| TF-IDF Vectorizer   | Feature Engineering       |
| Logistic Regression | Classification Model      |
| Streamlit           | Web Application Framework |
| Joblib              | Model Serialization       |

---

## 📊 Dataset

**Dataset:** Sentiment140

* Original Dataset Size: 1.6 Million Tweets
* Training Sample Used: 50,000 Tweets
* Labels:

  * Positive
  * Negative

Dataset Source:
https://www.kaggle.com/datasets/kazanova/sentiment140

---

## 🤖 Machine Learning Pipeline

1. Load and preprocess tweet data
2. Convert text into numerical features using TF-IDF
3. Split data into training and testing sets
4. Train Logistic Regression classifier
5. Evaluate model performance
6. Save trained model and vectorizer
7. Deploy predictions through Streamlit interface

---

## 📈 Model Performance

| Metric           | Value               |
| ---------------- | ------------------- |
| Training Samples | 50,000              |
| Test Split       | 20%                 |
| Model            | Logistic Regression |
| Accuracy         | 74.93%              |

---

## 🎯 Features

✅ Real-time sentiment prediction

✅ Confidence score estimation

✅ Interactive Streamlit UI

✅ Machine Learning model persistence

✅ Scalable architecture for cloud deployment

---

## 📂 Project Structure

```text
sentiment-analysis/
│
├── sentiment_analysis_dataset/
├── app.py
├── train_v3.py
├── sentiment_model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
└── venv/
```

---

## ▶️ Installation

### Clone Repository

```bash
git clone <repository-url>
cd sentiment-analysis
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Application

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## 🔍 Example

**Input**

```text
I absolutely love this product. It exceeded my expectations.
```

**Prediction**

```text
Positive 😊
Confidence Score: 94%
```

---

## 🌱 Future Improvements

* Multi-class sentiment analysis (Positive, Neutral, Negative)
* Deep Learning models (LSTM, BERT)
* Azure Cloud Deployment
* Real-time Twitter sentiment monitoring
* Advanced NLP preprocessing

---

## 👩‍💻 Author

Debalina

Machine Learning • Data Analytics • AI Applications
