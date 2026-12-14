# Machine Learning Group Project: Education and Career Success

This repository contains the files for our group project in the **Machine Learning** course (May 2025). The project explores the factors that influence career success by building models that predict a graduate's **Starting Salary** and **Career Satisfaction** from academic, personal and lifestyle data.

Using the **"Education and Career Success" dataset from Kaggle**, we implemented and compared three regression models, studied why they failed on the original data, and showed how they perform on a dataset with clearer signals.

Special thanks to my project partner and good friend Giannis Plexousakis.
The project received a grade of **9/10**.

### 🔬 Research Goal

Can a student's academic record (GPA, SAT score, university ranking), experience (internships, projects, certifications), soft skills and lifestyle habits predict their **starting salary** and **career satisfaction**? And which of these factors matter most?

### 📂 Repository Structure

All files are inside `Project_Manoledaki_Plexousakis/`:

| File | Description |
| --- | --- |
| `Final_Report_{Manoledaki_Plexousakis}.pdf` | Full written report |
| `Final_Presentation_Manoledaki_Plexousakis.pdf` | Presentation slides |
| `code_for_DS1{...}.py` | Models trained on the original dataset (DS1) |
| `code_for_DS3{...}.py` | Models trained on the enhanced dataset (DS3) |
| `education_career_success(DS1).csv` | Original Kaggle dataset (5,000 students, 20 features) |
| `education_career_performance(DS2).CSV` | Alternative dataset (2,000 students, 28 features) |
| `enhanced_dataset(DS3).csv` | Final enhanced dataset (3,000 students) |

### 🛠️ Methodology & Tools

* **Preprocessing:** Numerical features scaled with `StandardScaler`, categorical features (Gender, Field of Study, Job Level) encoded with `OneHotEncoder`, combined through a `ColumnTransformer`. 75% / 25% train-test split.
* **Multivariate Linear Regression:** Predicts both targets at once (`Y = XΘ + ε`).
* **Neural Network (`MLPRegressor`):** Two hidden layers of 32 neurons, ReLU activation, Adam optimizer and L2 regularization (`alpha = 0.1`).
* **Support Vector Regression (SVR):** `linear` and `rbf` kernels, with `C`, `epsilon` and the kernel tuned by `GridSearchCV` (3-fold cross-validation).
* **Evaluation:** Mean Squared Error (MSE), R² score and a custom accuracy metric (share of predictions within ±10% of the true value), plus real-vs-predicted scatter plots.

The analysis was done in **Python** with `pandas`, `NumPy`, `scikit-learn`, `matplotlib` and `seaborn`.

### 🧪 From DS1 to DS3

All three models failed on the original dataset (DS1): R² scores were near zero or negative, meaning they did no better than predicting the mean. Since this pointed to a lack of learnable patterns in the data rather than to the models, we built an **enhanced dataset (DS3)**:

1. Adjusted the target variables to give them a clearer trend (Career Satisfaction became a continuous value from 1 to 10).
2. Started from the richer feature set of DS2 (adding study hours, sleep, screen time, commute time, etc.) and added 1,000 synthetic student profiles, for 3,000 records in total.

### 📊 Key Findings & Conclusion

| Model | R² Salary (DS1) | R² Salary (DS3) | R² Satisfaction (DS3) | ±10% Accuracy Salary (DS3) |
| --- | --- | --- | --- | --- |
| Linear Regression | −0.0071 | 0.9525 | 0.6766 | 85.60% |
| Neural Network | −0.4703 | 0.9523 | 0.5362 | 82.67% |
| **SVR** | −0.0140 | **0.9533** | 0.6753 | **86.27%** |

* **SVR was the best model** on DS3, and `GridSearchCV` chose a **linear kernel** for both targets.
* On DS3, the **job level** and **field of study** had the largest effect on starting salary, while **work-life balance**, **soft skills** and **networking** drove career satisfaction.
* The main lesson is the **importance of data quality**: the same models went from useless to highly accurate once the data had real signal. Predicting career outcomes from real-world data remains hard, because many factors (personality, personal circumstances) aren't captured as features.

The dataset was found on Kaggle: https://www.kaggle.com/datasets/adilshamim8/education-and-career-success
