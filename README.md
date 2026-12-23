# ❤️ Heart Disease Prediction using Ensemble Machine Learning

> A machine learning project focused on predicting the presence of heart disease using advanced ensemble learning techniques, hyperparameter optimization, and exploratory data analysis.

---

## 🚀 Project Overview

Heart disease remains one of the leading causes of death worldwide. Early prediction can help improve diagnosis and treatment planning.

This project leverages powerful machine learning algorithms such as **XGBoost**, **LightGBM**, and **Voting Ensemble Classifiers** to predict whether a patient has heart disease based on various medical and physiological attributes.

The project also includes:

* 📊 Exploratory Data Analysis (EDA)
* ⚡ Hyperparameter Optimization using Optuna
* 🧠 Ensemble Learning
* 📈 ROC-AUC Based Evaluation
* 🏗️ Custom Feature Engineering Pipeline

---

# 👨‍💻 Author

| Name                | Roll Number   |
| ------------------- | ------------- |
| **Anmol Kumar Rai** | **245UAI020** |

---

# 🎯 Problem Statement

Given a set of medical and physiological features such as:

* Age
* Blood Pressure
* Cholesterol
* Chest Pain Type
* Exercise Induced Angina
* Maximum Heart Rate
* ST Depression
* Number of Major Vessels

predict whether the patient has **heart disease** or not.

This is a **binary classification problem**:

| Class | Meaning                   |
| ----- | ------------------------- |
| `1`   | Presence of Heart Disease |
| `0`   | Absence of Heart Disease  |

---

# 📂 Dataset Information

| Property         | Detail                       |
| ---------------- | ---------------------------- |
| 📌 Source        | Kaggle Heart Disease Dataset |
| 🧠 Problem Type  | Binary Classification        |
| 🎯 Target Column | Heart Disease                |
| 📊 Classes       | Presence / Absence           |
| ❌ Missing Values | None                         |

---

# 📊 Exploratory Data Analysis (EDA)

The following visualizations were generated to better understand the dataset:

* 📈 Target Distribution
* 🔥 Correlation Heatmap
* 👴 Age vs Heart Disease
* ❤️ Chest Pain Type vs Heart Disease
* 📉 ROC Curve
* 📦 Confusion Matrix

---

## 🔍 Key Insights

* Chest pain type has strong correlation with heart disease.
* Exercise-induced angina significantly impacts prediction.
* ST depression and maximum heart rate are highly informative features.
* Dataset contains no missing values, making preprocessing cleaner and more reliable.

---

# ⚙️ Feature Engineering

The project pipeline includes:

* ✅ Target Label Encoding

  * Presence → `1`
  * Absence → `0`
* ✅ Custom Feature Engineering Pipeline
* ✅ Stratified K-Fold Cross Validation
* ✅ Ensemble Learning Techniques
* ✅ GPU Accelerated Training

---

# 🤖 Models Used

| Model                | Description                                  |
| -------------------- | -------------------------------------------- |
| 🚀 XGBoost           | Gradient boosting based ensemble model       |
| ⚡ LightGBM           | High-performance boosting framework          |
| 🧠 Voting Classifier | Soft voting ensemble of XGBoost and LightGBM |

---

# 🔬 Hyperparameter Optimization

Optuna was used for advanced hyperparameter tuning of:

* Learning Rate
* Max Depth
* Number of Estimators
* Regularization Parameters
* Subsample Ratios
* Column Sampling Ratios

This helped improve model generalization and ROC-AUC performance.

---

# 📏 Evaluation Metrics

Primary evaluation metric:

* 🎯 ROC-AUC Score

Additional evaluation techniques:

* 📈 ROC Curve
* 📦 Confusion Matrix
* 🔁 Stratified Cross Validation

---

# 🗂️ Project Structure

```text
COLLEGE_PROJECT/
|
|-- data/
|   `-- train.csv
|
|-- eda/
|   |-- age_vs_heart-disease.png
|   |-- chest-pain_vs-heart-disease.png
|   |-- confusion_matrix.png
|   |-- correlation_heatmap.png
|   |-- roc_curve.png
|   `-- target_distribution.png
|
|-- model/
|   `-- ensemble_model.pkl
|
|-- notebook/
|   `-- main.ipynb
|
|-- requirements.txt
|-- README.md
`-- .gitignore
```

---

# 🖼️ Visualizations

## 📊 Target Distribution

![Target Distribution](eda/target_distribution.png)

---

## 🔥 Correlation Heatmap

![Correlation Heatmap](eda/correlation_heatmap.png)

---

## ❤️ Chest Pain Type vs Heart Disease

![Chest Pain vs Heart Disease](eda/chest-pain_vs-heart-disease.png)

---

## 📈 ROC Curve

![ROC Curve](eda/roc_curve.png)

---

# 📚 Libraries Used

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* xgboost
* lightgbm
* catboost
* optuna
* joblib

---

# 💻 Installation

```bash
pip install -r requirements.txt
```

---

# ▶️ How to Run

1. Clone or download this repository
2. Install all dependencies
3. Open `main.ipynb`
4. Run all notebook cells sequentially
5. Trained model will be saved inside the `model/` folder

---

# 🚀 Future Improvements

* 🌐 Streamlit Deployment
* 📊 SHAP Explainability Visualizations
* 🧠 Advanced Feature Engineering
* ☁️ Cloud Deployment
* 📱 Interactive Web Application

---

# 👨‍💻 Author

## **Anmol Kumar Rai**
