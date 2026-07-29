# Manufacturing Quality Rating Prediction using XGBoost

## 1. Introduction & Overview

In high-volume manufacturing environments, traditional quality control relies heavily on post-production inspection. This reactive approach often leads to material wastage, unnecessary scrap costs, and delayed detection of process anomalies.

This project implements an end-to-end Machine Learning pipeline using **XGBoost** to predict product **Quality Ratings** in real time during the manufacturing process. By leveraging real-time operational parameters, manufacturers can shift from reactive quality checks to proactive, predictive quality control, optimizing process settings and reducing defect rates.

---

## 2. Business Problem

Manufacturing facilities face several operational challenges regarding product quality:
* **Delayed Quality Feedback:** Defective products are identified only after the production cycle completes.
* **High Scrap & Rework Costs:** Operating under sub-optimal process parameters consumes energy and raw materials to yield un-saleable items.
* **Manual Inspection Overhead:** Physical quality testing is resource-intensive and creates production bottlenecks.
* **Unclear Parameter Sensitivity:** Operators lack data-driven clarity on which process variables (e.g., temperature vs. pressure) most significantly impact output quality.

---

## 3. Project Objective & Workflow

The primary objective is to build a high-precision regression model that continuously predicts the **Quality Rating** of manufactured items based on sensor readings and process metrics.

### Machine Learning Pipeline:

## 4. Dataset Description & Features

The dataset comprises **3,957 records** with process metrics and interaction terms:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| **Temperature (°C)** | Numerical | Process temperature in degrees Celsius |
| **Pressure (kPa)** | Numerical | Applied process pressure in kilopascals |
| **Temperature × Pressure** | Numerical | Engineered interaction parameter capturing combined effects |
| **Material Fusion Metric** | Numerical | Derived fusion measurement ($\text{Temp}^2 + \text{Pressure}^3$) |
| **Material Transformation Metric** | Numerical | Derived transformation metric ($\text{Temp}^3 - \text{Pressure}^2$) |
| **Quality Rating** *(Target)* | Numerical | Overall product quality score (Range: 1 to 100) |

---

## 5. Exploratory Data Analysis (EDA) Highlights

* **Data Quality:** Zero missing values across all 3,957 rows.
* **Distribution & Outliers:** Target variable (`Quality Rating`) distribution exhibits negative skewness, with the majority of products achieving near-100 quality scores. Outlier boxplots confirmed variability under extreme thermal conditions.
* **Correlation Analysis:** Linear correlation with the target variable (`Quality Rating`) revealed:
  * **Material Transformation Metric:** $-0.576$
  * **Material Fusion Metric:** $-0.512$
  * **Temperature (°C):** $-0.461$
  * **Temperature × Pressure:** $-0.258$
  * **Pressure (kPa):** $+0.013$

---

## 6. Model Training & Evaluation

The predictive engine utilizes an **XGBoost Regressor**, optimized via **GridSearchCV** with 5-fold cross-validation.

### Hyperparameter Tuning Grid
* `learning_rate`: `[0.1, 0.2, 0.3]`
* `max_depth`: `[3, 4, 5]`
* `n_estimators`: `[50]`
* `subsample`: `[0.8, 0.9]`
* `colsample_bytree`: `[0.8, 0.9]`

### Initial Model Performance (All Features)
* **Dataset Split:** 80% Train / 20% Test
* **$R^2$ Score:** $\approx 0.9972 - 0.9980$
* **Mean Absolute Percentage Error (MAPE):** $\approx 0.49\%$

---

## 7. Feature Importance & Model Refinement

XGBoost feature importance evaluation revealed a heavy concentration of predictive power in only two features:

| Feature | Feature Importance (%) |
| :--- | :--- |
| **Temperature (°C)** | **~66.7%** |
| **Material Transformation Metric** | **~33.1%** |
| **Pressure (kPa)** | ~0.07% |
| **Temperature × Pressure** | ~0.06% |
| **Material Fusion Metric** | ~0.05% |

### Retrained Parsimonious Model
By pruning low-impact variables and retraining the model using **only Temperature (°C) and Material Transformation Metric**, performance improved slightly while drastically simplifying deployment:

* **Refined $R^2$ Score:** **0.9983** ($99.83\%$ variance explained)
* **Refined MAPE:** **0.35% - 0.40%** (Less than $0.5\%$ average relative error)

---

## 8. Key Findings & Manufacturing Insights

1. **Temperature is the Dominant Factor:** Accounting for roughly **66.7%** of predictive importance, temperature control is the single most critical leverage point for product quality.
2. **Material Transformation Over Pressure:** The **Material Transformation Metric** provides **33.1%** of predictive power, whereas standalone pressure contributes under **0.1%**. Monitoring material dynamics provides far more insight than monitoring raw pressure gauge values.
3. **Model Simplification:** Pruning redundant features (pressure, fusion metric, interaction term) enhanced model $R^2$ to **0.9983** and reduced MAPE to **0.35%**, proving that a 2-feature model is superior for real-time edge deployment.
4. **Real-Time Quality Inference:** ML models can effectively replace or augment manual quality inspections, giving machine operators instantaneous feedback.

---

## 9. Business Impact

* **Defect Reduction:** Identifies out-of-spec batches early in the cycle before complete processing, saving raw materials.
* **Lower Inspection Expenses:** Reduces the need for destructive testing and labor-intensive manual inspections.
* **Real-Time Process Control:** Empowers plant operators to dynamically adjust thermal controls based on live model predictions.
* **Simplified Edge Deployment:** A streamlined two-feature model reduces sensor hardware costs and computational latency on shop-floor devices.

---

## 10. Tools & Technologies Used

* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (Train-Test Split, Metrics, GridSearchCV)
* **Gradient Boosting:** XGBoost
