#!/usr/bin/env python
# coding: utf-8

# In[1]:


# tem3214, tem3217
# Despoina Paraskevi Manoledaki, Ioannis Plexousakis
#---------------------------------------------------------DS1--------------------------------------------------------------
#--------------------------------------------------------------------------------------------------------------------------
# Import libraries
#--------------------------------------------------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

#-------------------------------------------------------------------------------------------------------------------------
# Load the dataset and separate in train and test sets
#-------------------------------------------------------------------------------------------------------------------------
data = pd.read_csv('education_career_success(DS1).csv')

train_set = data.iloc[:3750, 1:]
test_set = data.iloc[3750:, 1:]

#-------------------------------------------------------------------------------------------------------------------------
# Separate in features and targets
#-------------------------------------------------------------------------------------------------------------------------
target_cols = ['Starting_Salary', 'Career_Satisfaction']

x_train = train_set.drop(columns = target_cols)
y_train = train_set[target_cols]

x_test = test_set.drop(columns = target_cols)
y_test = test_set[target_cols]

Y_test_original = y_test.copy()
Y_train_original = y_train.copy()

#-------------------------------------------------------------------------------------------------------------------------
# Determine the category of the variables
#-------------------------------------------------------------------------------------------------------------------------
numeric = ['Age', 'High_School_GPA', 'SAT_Score', 'University_Ranking', 'University_GPA',
           'Internships_Completed', 'Projects_Completed', 'Certifications','Soft_Skills_Score',
           'Networking_Score', 'Job_Offers', 'Years_to_Promotion', 'Work_Life_Balance']

categorical = ['Gender', 'Field_of_Study', 'Current_Job_Level', 'Entrepreneurship']

#-------------------------------------------------------------------------------------------------------------------------
# Normalize variables (Numeric with StandardScaler() and Categorical with OneHotEncoder())
#-------------------------------------------------------------------------------------------------------------------------
preprocessor1 = ColumnTransformer(
    transformers = [('num', StandardScaler(), numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)], remainder='passthrough')

preprocessor2 = StandardScaler()
X_train_scaled = preprocessor1.fit_transform(x_train)
Y_train_scaled = preprocessor2.fit_transform(y_train)

X_test_scaled = preprocessor1.transform(x_test) 
Y_test_scaled = preprocessor2.transform(y_test) 
preprocessor_Y = preprocessor2

#------------------------------------------------------------------------------------------------------------------------
# Depiction of the Dataframe
#------------------------------------------------------------------------------------------------------------------------
ohe = preprocessor1.named_transformers_['cat']
encoded_cat_names = ohe.get_feature_names_out(categorical)

final_feature_names = numeric + list(encoded_cat_names)

X_train = pd.DataFrame(X_train_scaled, columns=final_feature_names)
X_test = pd.DataFrame(X_test_scaled, columns=final_feature_names)

Y_train = pd.DataFrame(Y_train_scaled, columns = target_cols)
Y_test = pd.DataFrame(Y_test_scaled, columns = target_cols)

#------------------------------------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------Multivariate Linear Regression--------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------

#----------------------------------------------------------------------------------------------------------------------
# Train Multivariate Linear Regression model
#----------------------------------------------------------------------------------------------------------------------
model = LinearRegression()
model.fit(X_train, Y_train)

#----------------------------------------------------------------------------------------------------------------------
# Predict on test set
#----------------------------------------------------------------------------------------------------------------------
Y_pred = model.predict(X_test)

#----------------------------------------------------------------------------------------------------------------------
# Evaluate the model
#----------------------------------------------------------------------------------------------------------------------
print("\n------------------------------------Multivariate Linear Regression Results------------------------------------")
print("\n1.Evaluation of Test Set")
# MSE, R² Score
Y_pred_reg = pd.DataFrame(Y_pred, columns=target_cols)
Y_pred_reg_real = preprocessor_Y.inverse_transform(Y_pred_reg)

for i, col in enumerate(target_cols):
    mse = mean_squared_error(Y_test_original.iloc[:, i], Y_pred_reg_real[:, i])
    r2 = r2_score(Y_test_original.iloc[:, i], Y_pred_reg_real[:, i])
    print(f"\nGoal: {col}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R² Score: {r2:.4f}")

#-----------------------------------------------------------------------------------------------------------------------
# Coefficients (θ) for each target variable
#-----------------------------------------------------------------------------------------------------------------------
coefficients = pd.DataFrame(model.coef_.T, columns=target_cols, index=X_train.columns)

print("\nCoefficients θ for independent variables:")
print(coefficients.round(4))

print("\nIntercepts (θ_0):")
for col, intercept in zip(target_cols, model.intercept_):
    print(f"{col}: {intercept:.4f}")

#------------------------------------------------------------------------------------------------------------------------
# Accuracy 
#------------------------------------------------------------------------------------------------------------------------
def custom_accuracy(y_true, y_pred, rel_tolerance=0.1):
    non_zero_mask = np.abs(y_true) > 1e-6
    return np.mean(np.abs(y_true[non_zero_mask] - y_pred[non_zero_mask]) / np.abs(y_true[non_zero_mask]) < rel_tolerance)

print("\nAccuracy within ±10% Tolerance (Multivariate Linear Regression - Original Scale):\n")
acc_salary_reg = custom_accuracy(Y_test_original['Starting_Salary'].values, Y_pred_reg_real[:, 0], rel_tolerance=0.1)
acc_satisfaction_reg = custom_accuracy(Y_test_original['Career_Satisfaction'].values, Y_pred_reg_real[:, 1], rel_tolerance=0.1)
print(f"Starting Salary (±10%): {acc_salary_reg*100:.2f}%")
print(f"Career Satisfaction (±10%): {acc_satisfaction_reg*100:.2f}%")

#-------------------------------------------------------------------------
# Predict on training set for a better check on our model training
#-------------------------------------------------------------------------
Y_train_pred = model.predict(X_train)
Y_train_pred_reg = preprocessor_Y.inverse_transform(Y_train_pred)
#-------------------------------------------------------------------------
# Evaluate the model on training set
#-------------------------------------------------------------------------
print("\n2.Evaluation of Training Set")

for i, col in enumerate(target_cols):
    mse_train = mean_squared_error(Y_train_original.iloc[:, i], Y_train_pred_reg[:, i])
    r2_train = r2_score(Y_train_original.iloc[:, i], Y_train_pred_reg[:, i])
    print(f"\nGoal: {col}")
    print(f"Mean Squared Error (MSE): {mse_train:.4f}")
    print(f"R² Score: {r2_train:.4f}")

#-------------------------------------------------------------------------
# Accuracy Tolerance
#-------------------------------------------------------------------------
print("\nAccuracy within ±10% Tolerance for the Training Set (Original Data):\n")
for col in target_cols:
    acc_train = custom_accuracy(Y_train_original[col].values, Y_train_pred_reg[:, target_cols.index(col)])
    print(f"{col}: {acc_train*100:.2f}%")

#------------------------------------------------------------------------------------------------------------------------------------------------------
#--------------------------------------------------------------Neural Network--------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------
print("\n--------------------------------------------Neural Network Results--------------------------------------------")
#---------------------------------------------------------------------------------------------------------------------
# Define the parameters of the Neural Network
#---------------------------------------------------------------------------------------------------------------------
model_nn = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=1000, random_state=42, alpha = 0.1)

#----------------------------------------------------------------------------------------------------------------------
# Train Neural Network
#----------------------------------------------------------------------------------------------------------------------
model_nn.fit(X_train_scaled, Y_train_scaled)

#----------------------------------------------------------------------------------------------------------------------
# Predict on test set
#----------------------------------------------------------------------------------------------------------------------
Y_pred_nn_scaled = model_nn.predict(X_test_scaled)
Y_pred_nn = preprocessor_Y.inverse_transform(Y_pred_nn_scaled)

for i, col in enumerate(target_cols):
    mse = mean_squared_error(Y_test_original.iloc[:, i], Y_pred_nn[:, i])
    r2 = r2_score(Y_test_original.iloc[:, i], Y_pred_nn[:, i])
    print(f"\nVariable: {col}")
    print(f"MSE: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")

print("\nAccuracy within ±10% Tolerance (Neural Network - Original Scale):")
acc_salary_nn = custom_accuracy(Y_test_original['Starting_Salary'].values, Y_pred_nn[:, 0], rel_tolerance=0.1)
acc_satisfaction_nn = custom_accuracy(Y_test_original['Career_Satisfaction'].values, Y_pred_nn[:, 1], rel_tolerance=0.1)
print(f"Starting Salary (±10%): {acc_salary_nn*100:.2f}%")
print(f"Career Satisfaction (±10%): {acc_satisfaction_nn*100:.2f}%")

#------------------------------------------------------------------------------------------------------------------------------------------------------
#---------------------------------------------------------Support Vector Regression--------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------
print("\n---------------------------------------Support Vector Regression Results---------------------------------------")
svr_models = {}
Y_pred_svr_combined = np.zeros_like(Y_test_scaled)

#-----------------------------------------------------------------------------------------------------------------------
# GridSearchCV for finding the best parameters for SVR
#-----------------------------------------------------------------------------------------------------------------------
param_grid_svr = {'C': [0.1, 1, 10, 100], 'epsilon': [0.01, 0.1, 0.2, 0.5], 'kernel': ['rbf', 'linear']}

grid_search_svr_salary = GridSearchCV(SVR(), param_grid_svr, cv=3,
                                      scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_svr_salary.fit(X_train_scaled, Y_train_scaled[:, 0]) 

print(f"\nBest SVR params for Starting_Salary: {grid_search_svr_salary.best_params_}")
print(f"Best SVR score (negative MSE) for Starting_Salary: {grid_search_svr_salary.best_score_:.4f}")

grid_search_svr_satisfaction = GridSearchCV(SVR(), param_grid_svr, cv=3,
                                           scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
grid_search_svr_satisfaction.fit(X_train_scaled, Y_train_scaled[:, 1]) 

print(f"\nBest SVR params for Career_Satisfaction: {grid_search_svr_satisfaction.best_params_}")
print(f"Best SVR score (negative MSE) for Career_Satisfaction: {grid_search_svr_satisfaction.best_score_:.4f}")

best_svr_salary_model = grid_search_svr_salary.best_estimator_
best_svr_satisfaction_model = grid_search_svr_satisfaction.best_estimator_

y_pred_svr_scaled_salary = best_svr_salary_model.predict(X_test_scaled)
y_pred_svr_scaled_satisfaction = best_svr_satisfaction_model.predict(X_test_scaled)

#-----------------------------------------------------------------------------------------------------------------------
# Combine for inverse transform
#-----------------------------------------------------------------------------------------------------------------------
Y_pred_svr_combined_tuned = np.c_[y_pred_svr_scaled_salary, y_pred_svr_scaled_satisfaction]
Y_pred_svr_tuned = preprocessor_Y.inverse_transform(Y_pred_svr_combined_tuned)

print("\nSupport Vector Regression Results (Original Scale):")
for i, col in enumerate(target_cols):
    mse = mean_squared_error(Y_test_original.iloc[:, i], Y_pred_svr_tuned[:, i])
    r2 = r2_score(Y_test_original.iloc[:, i], Y_pred_svr_tuned[:, i])
    print(f"\nVariable: {col}")
    print(f"MSE: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")
print("\nAccuracy within ±10% Tolerance (Support Vector Regression - Original Scale):")
acc_salary_svr = custom_accuracy(Y_test_original['Starting_Salary'].values, Y_pred_svr_tuned[:, 0], rel_tolerance=0.1)
acc_satisfaction_svr = custom_accuracy(Y_test_original['Career_Satisfaction'].values, Y_pred_svr_tuned[:, 1], rel_tolerance=0.1)
print(f"Starting Salary (±10%): {acc_salary_svr*100:.2f}%")
print(f"Career Satisfaction (±10%): {acc_satisfaction_svr*100:.2f}%")


# In[2]:


import seaborn as sns
print("\n-----------------------------------Plots for Multivariate Linear Regression Model---------------------------------------")
print("\n1. Plots for the test set")
fig, axes = plt.subplots(1, 2, figsize=(16, 6)) 

sns.scatterplot(x=Y_test_original['Starting_Salary'], y=Y_pred_reg_real[:, 0], ax=axes[0])
axes[0].plot([min(Y_test_original['Starting_Salary']), max(Y_test_original['Starting_Salary'])],
             [min(Y_test_original['Starting_Salary']), max(Y_test_original['Starting_Salary'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[0].set_xlabel('Real Starting Salary ($)')
axes[0].set_ylabel('Predicted Starting Salary ($)')
axes[0].set_title('Linear Regression: Real vs. Predicted Starting Salary')
axes[0].grid(True)
axes[0].legend()

sns.scatterplot(x=Y_test_original['Career_Satisfaction'], y=Y_pred_reg_real[:, 1], ax=axes[1])
axes[1].plot([min(Y_test_original['Career_Satisfaction']), max(Y_test_original['Career_Satisfaction'])],
             [min(Y_test_original['Career_Satisfaction']), max(Y_test_original['Career_Satisfaction'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[1].set_xlabel('Real Career Satisfaction')
axes[1].set_ylabel('Predicted Career Satisfaction')
axes[1].set_title('Linear Regression: Real vs. Predicted Career Satisfaction')
axes[1].grid(True)
axes[1].legend()

plt.tight_layout() 
plt.show()

print("\n2. Plots for the training set")
fig, axes = plt.subplots(1, 2, figsize=(16, 6)) 

sns.scatterplot(x=y_train['Starting_Salary'], y=Y_train_pred_reg[:, 0], ax=axes[0])
axes[0].plot([min(y_train['Starting_Salary']), max(y_train['Starting_Salary'])],
             [min(y_train['Starting_Salary']), max(y_train['Starting_Salary'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[0].set_xlabel('Real Starting Salary ($)')
axes[0].set_ylabel('Predicted Starting Salary ($)')
axes[0].set_title('Linear Regression: Real vs. Predicted Starting Salary')
axes[0].grid(True)
axes[0].legend()

sns.scatterplot(x=y_train['Career_Satisfaction'], y=Y_train_pred_reg[:, 1], ax=axes[1])
axes[1].plot([min(y_train['Career_Satisfaction']), max(y_train['Career_Satisfaction'])],
             [min(y_train['Career_Satisfaction']), max(y_train['Career_Satisfaction'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[1].set_xlabel('Real Career Satisfaction')
axes[1].set_ylabel('Predicted Career Satisfaction')
axes[1].set_title('Linear Regression: Real vs. Predicted Career Satisfaction')
axes[1].grid(True)
axes[1].legend()

plt.tight_layout() 
plt.show()

print("\n-----------------------------------Plots for Neural Network---------------------------------------")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.scatterplot(x=Y_test_original['Starting_Salary'], y=Y_pred_nn[:, 0], ax=axes[0])
axes[0].plot([min(Y_test_original['Starting_Salary']), max(Y_test_original['Starting_Salary'])],
             [min(Y_test_original['Starting_Salary']), max(Y_test_original['Starting_Salary'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[0].set_xlabel('Real Starting Salary ($)')
axes[0].set_ylabel('Predicted Starting Salary ($)')
axes[0].set_title('Neural Network: Real vs. Predicted Starting Salary')
axes[0].grid(True)
axes[0].legend()

sns.scatterplot(x=Y_test_original['Career_Satisfaction'], y=Y_pred_nn[:, 1], ax=axes[1])
axes[1].plot([min(Y_test_original['Career_Satisfaction']), max(Y_test_original['Career_Satisfaction'])],
             [min(Y_test_original['Career_Satisfaction']), max(Y_test_original['Career_Satisfaction'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[1].set_xlabel('Real Career Satisfaction')
axes[1].set_ylabel('Predicted Career Satisfaction')
axes[1].set_title('Neural Network: Real vs. Predicted Career Satisfaction')
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.show()

print("\n-----------------------------------Plots for Support Vector Regression---------------------------------------")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot for Starting_Salary
sns.scatterplot(x=Y_test_original['Starting_Salary'], y=Y_pred_svr_tuned[:, 0], ax=axes[0])
axes[0].plot([min(Y_test_original['Starting_Salary']), max(Y_test_original['Starting_Salary'])],
             [min(Y_test_original['Starting_Salary']), max(Y_test_original['Starting_Salary'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[0].set_xlabel('Real Starting Salary ($)')
axes[0].set_ylabel('Predicted Starting Salary ($)')
axes[0].set_title('SVR: Real vs. Predicted Starting Salary')
axes[0].grid(True)
axes[0].legend()

sns.scatterplot(x=Y_test_original['Career_Satisfaction'], y=Y_pred_svr_tuned[:, 1], ax=axes[1])
axes[1].plot([min(Y_test_original['Career_Satisfaction']), max(Y_test_original['Career_Satisfaction'])],
             [min(Y_test_original['Career_Satisfaction']), max(Y_test_original['Career_Satisfaction'])],
             color='red', linestyle='--', label='Ideal Prediction')
axes[1].set_xlabel('Real Career Satisfaction')
axes[1].set_ylabel('Predicted Career Satisfaction')
axes[1].set_title('SVR: Real vs. Predicted Career Satisfaction')
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.show()

