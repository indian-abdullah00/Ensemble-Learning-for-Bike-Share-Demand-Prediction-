Kashif Ayaz Khan
DA25C011

# Ensemble Learning for Bike Share Demand Prediction 🚲



### A comparative study of Bagging, Boosting, and Stacking techniques to forecast hourly bike rentals.

---

## 📋 Project Overview

This project explores the application of advanced **ensemble learning techniques** to solve a complex time-series regression problem: predicting hourly bike rental demand. As a data scientist for a city's bike-sharing program, accurate forecasting is crucial for optimizing logistics, managing inventory, and ensuring user satisfaction.

The core objective is to move beyond simple baseline models and leverage the power of ensembles to manage the **bias-variance tradeoff**. We implement, tune, and compare three powerful strategies:

-   **Bagging**: To reduce model variance by averaging predictions from multiple models.
-   **Boosting**: To reduce model bias by building a sequence of models that correct prior errors.
-   **Stacking**: To combine diverse models using a meta-learner to find the optimal blend of their predictions.

The performance of each model is rigorously evaluated using **Root Mean Squared Error (RMSE)** to identify the most effective strategy for this real-world challenge.

---

## 📊 The Dataset

The analysis is performed on the **Bike Sharing Demand Dataset** from the UCI Machine Learning Repository.

-   **Size**: Contains 17,379 hourly observations over two years.
-   **Features**: Includes temporal information (`hour`, `weekday`, `season`) and weather conditions (`temperature`, `humidity`, `windspeed`).
-   **Target Variable**: `cnt` - the total count of hourly bike rentals.
-   **Challenge**: The dataset exhibits strong seasonality, non-linear relationships, and high variance, making it an ideal candidate for ensemble methods.

---

## ⚙️ Project Workflow

The project follows a structured data science workflow from data exploration to final model evaluation.

### 1. **Exploratory Data Analysis (EDA)**
-   **Hourly Trends**: Identified clear peaks during morning (7-9 AM) and evening (5-7 PM) commute hours.
-   **Weather Impact**: Confirmed a positive correlation between temperature and rental counts.
-   **Distribution**: The target variable `cnt` was found to be right-skewed, indicating most hours have low demand while a few have very high demand.

### 2. **Data Preprocessing**
-   **Feature Engineering**: Dropped irrelevant columns (`instant`, `dteday`) and data-leaking columns (`casual`, `registered`).
-   **Categorical Encoding**: Applied one-hot encoding to nominal features like `season`, `hour`, and `weekday`.
-   **Data Splitting**: Performed a **chronological 80/20 split** to ensure the model trains on past data and is tested on future data, preventing data leakage.

### 3. **Modeling and Evaluation**
Four distinct modeling approaches were implemented and compared:

| Model Type                      | Technique                                                                                             | Goal                               |
| ------------------------------- | ----------------------------------------------------------------------------------------------------- | ---------------------------------- |
| **Baseline**                    | Linear Regression & Decision Tree                                                                     | Establish a performance benchmark. |
| **Bagging Regressor**           | An ensemble of Decision Trees trained on bootstrap samples.                                           | **Reduce Variance**.               |
| **Gradient Boosting Regressor** | A sequential ensemble where each tree corrects the errors of the previous one.                        | **Reduce Bias**.                   |
| **Stacking Regressor**          | A multi-layer ensemble using KNN, Bagging, and Gradient Boosting as base learners and Ridge as a meta-learner. | **Optimize Performance**.          |

---

## 🚀 Results and Key Findings

The final performance of all models was compared based on their RMSE on the unseen test set.

| Model                         | Test Set RMSE |
| ----------------------------- | :-----------: |
| **Gradient Boosting Regressor** |   **81.11**   |
| Stacking Regressor            |     87.75     |
| Baseline (Linear Regression)  |    133.84     |
| Bagging Regressor             |    155.75     |

### Conclusion

1.  **Gradient Boosting is the Champion**: The **Gradient Boosting Regressor** was the undisputed winner, achieving the lowest error by a significant margin. This indicates that the primary challenge in the dataset was **high bias**, which the model's sequential error-correcting approach effectively addressed.

2.  **Ensembles are Superior**: All advanced ensemble models demonstrated a clear advantage over the simple baseline, highlighting the necessity of using sophisticated techniques for complex regression tasks.

3.  **Understanding Bias vs. Variance**: While Bagging successfully reduced variance compared to a single Decision Tree, it was not enough to overcome the fundamental bias in the problem. Boosting's focus on bias reduction proved to be the more critical strategy for this dataset.

### Final Recommendation
For predicting hourly bike share demand, the **Gradient Boosting Regressor** is the recommended model. Its superior accuracy provides the most reliable foundation for making critical operational decisions.

---

## 🔧 How to Run this Project

To reproduce the analysis, please follow these steps:

### 1. **Prerequisites**
Ensure you have Python 3.x installed, along with the following libraries:
```
pandas
numpy
scikit-learn
matplotlib
seaborn
```
You can install them via pip:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 2. **Get the Data**
Download the `hour.csv` dataset and place it in the root directory of the project.

### 3. **Run the Analysis**
The entire workflow is contained within the `Bike_Share_Ensemble_Analysis.ipynb` Jupyter Notebook. Open the notebook and run all cells sequentially to perform the data processing, model training, and evaluation.

### Project File Structure
```
.
├── Bike_Share_Ensemble_Analysis.ipynb
├── hour.csv
├── images/
│   └── model_comparison.png
└── README.md
```
