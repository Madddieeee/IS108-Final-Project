# 🎓 EduPredict – Student Performance Prediction System
### IS 108 – Intelligence Systems | Final Project SY 2025-2026

---

## 📋 Overview
A Business Intelligence Predictive Modeling Application that implements and compares:
- **K-Nearest Neighbor (KNN)**
- **Support Vector Machine (SVM)**
- **Artificial Neural Network (ANN)**

---

## 🚀 How to Run

### Step 1 – Install Python
Make sure you have Python 3.9+ installed.
Download from: https://www.python.org/downloads/

### Step 2 – Install Dependencies
Open a terminal/command prompt in this folder and run:
```
pip install -r requirements.txt
```

### Step 3 – Run the App
```
streamlit run app.py
```
The app will open automatically in your browser at http://localhost:8501

---

## 📂 App Workflow

| Tab | Description |
|-----|-------------|
| 📂 Dataset | Upload CSV/Excel or use the built-in sample dataset |
| 🔧 Preprocessing | Handle missing values, encode categories, scale features |
| 🤖 Train Models | Train KNN, SVM, and ANN with one click |
| 📊 Evaluation | View accuracy, F1-score, confusion matrices, and comparison charts |
| 🔮 Predict | Input new student data and get an instant prediction |

---

## 🎛️ Sidebar Settings
- **KNN neighbors (k)** – Adjust the number of neighbors
- **Test set size** – Control the train/test split ratio
- **Random seed** – For reproducibility

---

## 📊 Sample Dataset
If you don't have a dataset, click **"Use Sample Dataset"** to load
a built-in dataset of **400 simulated students** with **7 features**:
- study_time, absences, prev_grade, parental_edu, internet, extra_activities, failures
- Target: grade (A / B / C / F)

Alternatively, you can use the real-world **UCI Student Performance Dataset**:
https://archive.ics.uci.edu/dataset/320/student+performance

---

## 👨‍💻 Built With
- Python · Streamlit · scikit-learn · pandas · matplotlib · seaborn
