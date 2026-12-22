:::writing{variant="document" id="63821"}
# 📧 Email Spam Detection System

An end-to-end Machine Learning project that classifies emails as **Spam** or **Not Spam** using Natural Language Processing (NLP) and Machine Learning algorithms.

## 🚀 Project Overview

The Email Spam Detection System analyzes email subject lines and message content to identify potentially unwanted or fraudulent emails.

The project uses TF-IDF for text feature extraction and compares multiple machine learning algorithms to select the best-performing model.

## 🎯 Objectives

- Detect spam and legitimate emails automatically.
- Apply NLP techniques to email text.
- Compare multiple machine learning algorithms.
- Evaluate model performance using standard metrics.
- Build an interactive web application using Streamlit.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Matplotlib and Seaborn
- Streamlit
- Joblib

## 📂 Project Structure

```text
spam_detection/
│
├── dataset/
│   └── spam.csv
│
├── models/
│   └── spam_model.pkl
│
├── results/
│   ├── label_distribution.png
│   ├── email_length.png
│   ├── links_analysis.png
│   ├── sender_reputation.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Machine Learning Workflow

1. Dataset collection and loading.
2. Exploratory Data Analysis (EDA).
3. Data cleaning and preprocessing.
4. Text feature extraction using TF-IDF.
5. Splitting data into training and testing sets.
6. Training multiple machine learning models.
7. Comparing model performance.
8. Saving the best-performing model.
9. Deploying predictions through Streamlit.

## 🤖 Machine Learning Algorithms

The following algorithms are compared:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)

## 📊 Model Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 💻 Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd spam_detection
```

### 2. Create virtual environment

```bash
python -m venv .venv
```

### 3. Activate environment (Windows)

```powershell
.venv\Scripts\Activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the model

```bash
python train_model.py
```

### 6. Launch the application

```bash
streamlit run app.py
```

## 🌐 Application Features

- User-friendly interface.
- Email subject and content input.
- Automatic spam classification.
- Instant prediction results.
- Interactive Streamlit interface.

## 🔮 Future Improvements

- Improve model performance using larger real-world datasets.
- Add email attachment and suspicious URL analysis.
- Experiment with advanced NLP techniques.
- Deploy the application online.
- Add explainable AI to understand classification decisions.

## 👩‍💻 Author

**Shubhi Saxena**

B.Tech – Artificial Intelligence and Machine Learning

## 📌 Disclaimer

This project is developed for educational purposes. Predictions are based on patterns learned from the training dataset and should not be treated as a guarantee of email safety.
:::
:::writing{variant="standard" id="62841"}
## Developer

**Shubhi Saxena**

GitHub: [@shubhisaxena2205-afk](https://github.com/shubhisaxena2205-afk)
:::