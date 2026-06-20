# Customer Churn Prediction
## Problem Statement

This project focuses on building a machine learning model to predict customer churn, i.e., whether a customer is likely to discontinue their subscription to a service, based on historical customer data.

## Business Understanding
In subscription-based businesses such as telecom services, customer retention plays a crucial role in maintaining revenue stability and long-term growth. A customer churn event represents a direct loss of revenue and also increases the cost burden associated with acquiring new customers to replace them. Therefore, understanding the factors that influence customer churn is essential for businesses to improve retention strategies. By analyzing customer behavior and service usage patterns, organizations can identify key drivers of churn and take proactive measures such as personalized offers, improved service quality, or targeted customer engagement to reduce attrition.

## Why Customer Churn Prediction

In the Internet Service Provider (ISP) industry, acquiring new customers is significantly more expensive than retaining existing ones. Customer acquisition typically involves substantial investments in marketing, advertising, and promotional activities, whereas customer retention generally requires comparatively lower costs. As a result, reducing customer attrition has a direct impact on business profitability. Identifying customers who are likely to discontinue their subscription enables organizations to take proactive measures to address potential issues, improve customer satisfaction, and implement targeted retention strategies. This makes customer churn prediction a critical real-world business problem.

## Why This Dataset (Telecom Customer Churn Dataset)
This project uses a real-world telecom customer churn dataset, which closely reflects practical business scenarios in the industry. The dataset contains multiple customer attributes such as demographics, service usage, and account information, making it suitable for building a predictive churn model. Additionally, the data requires meaningful preprocessing steps, including handling missing values, encoding categorical variables, and feature scaling. This provides an opportunity to work through a realistic machine learning pipeline, from raw data preparation to model building and evaluation.

## Project Structure

```text
customer_churn_prediction/
│
├── app/
│   └── streamlit_app.py              # Streamlit web application
│
├── data/
│   ├── raw_data/
│   │   └── Telco-Customer-Churn.csv  # Original dataset
│   │
│   └── processed_data/
│       └── processed_data.csv        # Cleaned & feature-engineered dataset
│
├── images/
│   ├── eda_images/                   # Exploratory Data Analysis visualizations
│   │   ├── ChurnDistribution.png
│   │   ├── Contract.png
│   │   ├── MonthlyCharges.png
│   │   ├── InternetService.png
│   │   ├── ...
│   │
│   └── ui_images/                    # Application screenshots
│       ├── ui.png
│       └── model_prediction_ui.png
│
├── models/
│   ├── base_models/                  # Baseline trained models
│   │   ├── LogisticRegression.pkl
│   │   ├── DecisionTreeClassifier.pkl
│   │   ├── RandomForestClassifier.pkl
│   │   ├── GradientBoostingClassifier.pkl
│   │   ├── KNeighborsClassifier.pkl
│   │   ├── SVC.pkl
│   │   ├── VotingClassifier.pkl
│   │   └── XGBClassifier.pkl
│   │
│   ├── smote_models/                 # Models trained after SMOTE oversampling
│   │   ├── LogisticRegression.pkl
│   │   ├── DecisionTreeClassifier.pkl
│   │   ├── RandomForestClassifier.pkl
│   │   ├── GradientBoostingClassifier.pkl
│   │   ├── KNeighborsClassifier.pkl
│   │   ├── SVC.pkl
│   │   ├── VotingClassifier.pkl
│   │   └── XGBClassifier.pkl
│   │
│   ├── tuned_models/                 # Hyperparameter tuned models
│   │   ├── RandomForestClassifier.pkl
│   │   ├── GradientBoostingClassifier.pkl
│   │   ├── DecisionTreeClassifier.pkl
│   │   ├── KNeighborsClassifier.pkl
│   │   └── XGBClassifier.pkl
│   │
│   └── best_params.json              # Best hyperparameters
│
├── reports/
│   ├── base_model_comparison.csv
│   ├── smote_model_comparison.csv
│   └── tuned_model_comparison.csv
│
├── src/
│   ├── EDA.py                        # Exploratory Data Analysis
│   ├── data_preprocessing.py         # Data cleaning & feature engineering
│   ├── model_training.py             # Baseline & SMOTE model training
│   ├── hyperparameter_tuning.py      # Hyperparameter optimization
│   └── tuned_model.py                # Final tuned model training
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset Description

The Telco Customer Churn dataset contains customer demographics, subscribed services, account information, billing details, and the target variable indicating whether a customer churned.

The dataset consists of:

Customer demographic information
Subscription details
Service-related features
Billing and payment information
Customer tenure
Churn status (Target Variable)

This combination of customer profile, service usage, and billing information makes the dataset suitable for developing a machine learning model to predict customer churn.

## Data Preprocessing
Data Cleaning

The Telco Customer Churn dataset required minimal preprocessing, indicating that it was already well-structured for machine learning tasks. The preprocessing focused primarily on correcting data inconsistencies and preparing the dataset for further analysis.

Handling customerID

The customerID column was removed because it serves only as a unique identifier for each customer. Since unique identifiers do not provide predictive information about customer behavior, retaining this feature would not contribute to the model's learning process.

Handling TotalCharges

During data exploration, it was observed that the TotalCharges column was stored as an object data type despite representing numerical values. Further inspection revealed that a small number of records contained blank spaces instead of numeric values. These values were converted to missing values (NaN) and subsequently removed, as they represented only a negligible portion of the dataset.

##  Feature Engineering
Tenure Group

Customers were grouped according to their subscription duration.

Reasoning

Customer behavior is expected to vary with subscription length. Customers who have recently joined the service may exhibit different retention patterns compared to customers who have remained with the company for several years. Grouping tenure allows these behavioral differences to be analyzed more effectively.

Total Services

A new feature, TotalServices, was created by counting the number of services subscribed to by each customer.

Reasoning

Rather than evaluating each service independently, the total number of subscribed services provides an overall measure of customer engagement. Customers utilizing multiple services may demonstrate different churn behavior compared to customers subscribed to only a few services.

Average Charges

A new feature, AverageCharges, was calculated as:

AverageCharges = TotalCharges / tenure

Reasoning

Customers may subscribe to multiple services, causing total charges to accumulate over time. Calculating the average monthly charge provides a normalized measure of customer spending that is independent of subscription duration.

## Exploratory Data Analysis (EDA)
Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to better understand customer behavior and identify factors that may influence customer churn. Both numerical and categorical features were analyzed to discover meaningful patterns before model development.

Key Insights
Churn Distribution

The target variable (Churn) exhibits an imbalanced class distribution, with significantly more customers remaining with the company than leaving. This class imbalance should be considered during model evaluation to ensure that performance metrics are interpreted appropriately.

Contract Type

Customers subscribed to month-to-month contracts exhibited the highest churn rate.

In contrast, customers with one-year and two-year contracts were considerably less likely to churn, suggesting that longer contractual commitments are associated with improved customer retention.

Customer Dependents

Customers with dependents demonstrated a lower churn rate than customers without dependents, indicating stronger customer retention among this group.

Internet Service

Customers without internet service consistently exhibited the lowest churn rate across several service-related analyses.

Among internet users, Fiber Optic customers showed the highest churn rate. This observation may indicate factors such as pricing, customer expectations, or service experience. However, additional business information would be required to determine the exact cause.

Online Backup

Customers without Online Backup experienced a noticeably higher churn rate compared to customers who subscribed to this service.

This suggests that customers utilizing additional service features may be more likely to remain with the company.

Online Security

Customers who did not subscribe to Online Security demonstrated a higher churn rate than customers using this service, indicating that customers utilizing security-related services may exhibit stronger retention.

Paperless Billing

Customers using Paperless Billing exhibited a higher churn rate compared to customers using traditional billing methods.

Partner Status

Customers with a partner were generally less likely to churn than customers without a partner, suggesting greater customer stability within this segment.

Senior Citizens

The churn rate among Senior Citizens was noticeably higher than that of non-senior customers, indicating that this customer segment may require additional attention in customer retention strategies.

Streaming Services

Customers subscribed to Streaming TV and Streaming Movies exhibited relatively higher churn rates compared to customers who did not subscribe to these services.

Phone Service

Although the majority of customers subscribed to Phone Service, the number of churned customers was also higher within this group due to its larger customer base. Therefore, this observation should be interpreted based on the churn ratio rather than the absolute number of customers.

Correlation Analysis

Correlation analysis revealed several meaningful relationships among the numerical features.

Total Charges demonstrated a strong positive correlation with Tenure, indicating that customers who remain with the company for longer periods naturally accumulate higher total charges.
Monthly Charges showed a strong positive relationship with Total Services, suggesting that customers subscribing to a greater number of services generally incur higher monthly costs.
Average Charges exhibited a very strong correlation with Monthly Charges, indicating that both variables capture similar spending behavior.

These relationships provide additional insights into customer subscription and billing patterns while helping identify potentially redundant features during model development.

## Business Insights

The exploratory analysis provides valuable business knowledge beyond model development.

Several customer segments—including month-to-month subscribers, Fiber Optic users, customers without Online Security or Online Backup, Senior Citizens, and customers using Paperless Billing—demonstrated relatively higher churn rates.

These observations can help organizations identify customer groups that may require additional attention before cancellation occurs.

Instead of applying the same retention strategy to every customer, the company can focus its efforts on high-risk customer segments by introducing targeted retention initiatives such as personalized offers, loyalty programs, service improvements, or enhanced customer support.

A more focused retention strategy may improve customer satisfaction, increase retention rates, and utilize customer retention resources more efficiently.

## Model Training

To identify the most effective algorithm for customer churn prediction, multiple machine learning models were trained and evaluated. Instead of relying on a single algorithm, models from different learning paradigms were selected to compare their strengths and weaknesses on the same dataset.

Models Used
Model	Reason for Selection
Logistic Regression	Serves as a strong baseline linear classifier. It models the probability of customer churn using the logistic (sigmoid) function and performs well when the relationship between features and the target is approximately linear.
K-Nearest Neighbors (KNN)	A distance-based learning algorithm that classifies customers based on the labels of their nearest neighbors. It helps determine whether local similarity between customers can effectively predict churn.
Decision Tree	A tree-based model that learns decision rules by recursively splitting the dataset using feature impurity measures. It is highly interpretable and captures non-linear relationships between variables.
Random Forest	An ensemble learning technique that combines multiple decision trees trained on random subsets of data and features. It reduces overfitting and generally improves prediction stability compared to a single decision tree.
Gradient Boosting	Builds trees sequentially, where each new tree attempts to correct the errors made by previous trees. This approach often produces stronger predictive performance by minimizing the overall loss function.
XGBoost	An optimized gradient boosting algorithm that uses second-order optimization (gradient and Hessian information) and similarity scores to determine the best tree splits. It includes built-in regularization and efficient parallel processing, making it one of the strongest ensemble algorithms for structured tabular data.
Support Vector Machine (SVM)	Finds the optimal decision boundary (hyperplane) that maximizes the margin between classes. It is effective for datasets where the classes can be separated in higher-dimensional feature space.
Voting Classifier	Combines predictions from multiple individual models to produce a final prediction. Soft voting was used to average predicted probabilities, leveraging the strengths of multiple algorithms for improved robustness.
Training Pipeline

Each model was trained using the same preprocessing pipeline to ensure a fair comparison.

The pipeline included:

Standardization of numerical features
One-Hot Encoding for nominal categorical variables
Ordinal Encoding for ordered categorical variables
Model fitting

Using a common preprocessing pipeline ensures that differences in performance arise from the learning algorithms themselves rather than differences in data preparation.

Handling Class Imbalance

Since the churn dataset is imbalanced, model performance was evaluated under two scenarios:

Baseline Models – Trained on the original imbalanced dataset.
SMOTE Models – Trained after applying Synthetic Minority Oversampling Technique (SMOTE) to balance the training data.

Comparing these two scenarios helps determine whether oversampling improves the model's ability to detect customers at risk of churning while maintaining overall predictive performance.

## Evaluation Metrics

Predicting customer churn is an imbalanced binary classification problem where the cost of different types of prediction errors is not the same. In particular, failing to identify a customer who is actually likely to churn (False Negative) can lead to customer loss and reduced future revenue. Therefore, evaluating models solely using accuracy is insufficient.

To obtain a more comprehensive evaluation, multiple classification metrics were used.

Accuracy

Accuracy measures the overall proportion of correctly classified customers.

Although it provides a general indication of model performance, it does not distinguish between correctly identifying churners and non-churners. In an imbalanced dataset, a model may achieve high accuracy simply by predicting the majority class.

Precision

Precision answers the question:

Among all customers predicted to churn, how many actually churned?

A high precision score indicates that when the model predicts a customer will churn, that prediction is usually correct.

This metric becomes important when unnecessary retention efforts are costly.

Recall

Recall answers the question:

Among all customers who actually churned, how many were successfully identified?

Recall is particularly important for customer churn prediction because missing a customer who is likely to churn represents a lost opportunity for intervention.

A higher recall means fewer potential churners are overlooked.

F1 Score

Neither Precision nor Recall alone provides a complete evaluation.

A model with very high recall may incorrectly classify many loyal customers as churners, while a model with very high precision may fail to identify many actual churners.

The F1 Score combines Precision and Recall into a single metric, providing a balanced measure of classification performance.

Since customer churn requires balancing both objectives, the F1 Score was used as the primary metric for comparing models.

ROC-AUC Score

The ROC curve evaluates model performance across multiple classification thresholds by comparing:

True Positive Rate (Recall)
False Positive Rate

The Area Under the ROC Curve (ROC-AUC) summarizes the model's ability to distinguish churners from non-churners regardless of the chosen probability threshold.

A higher ROC-AUC score indicates better overall discrimination between the two classes.

## Model comparision

Baseline Models (Without SMOTE)

| Model               |   Accuracy |  Precision | Recall |   F1-Score |    ROC-AUC |
| ------------------- | ---------: | ---------: | -----: | ---------: | ---------: |
| Logistic Regression |     0.8031 |     0.6492 | 0.5642 |     0.6037 |     0.8350 |
| Voting Classifier   |     0.7946 |     0.6332 | 0.5401 |     0.5830 |     0.8347 |
| Gradient Boosting   |     0.7925 |     0.6323 | 0.5241 |     0.5731 |     0.8391 |
| Random Forest       |     0.7896 |     0.6275 | 0.5134 |     0.5647 |     0.8328 |
| SVC                 |     0.7875 |     0.6354 | 0.4706 |     0.5407 |     0.7858 |
| XGBoost             |     0.7818 |     0.6031 | 0.5241 |     0.5608 |     0.8159 |
| KNN                 |     0.7733 |     0.5884 | 0.4893 |     0.5343 |     0.8050 |
| Decision Tree       |     0.7484 |     0.5313 | 0.4545 |     0.4899 |     0.7547 |

Baseline Model Inference

The baseline models were initially evaluated on the original imbalanced dataset. Although accuracy was relatively high (around 75–80%), accuracy alone is not an appropriate metric for customer churn prediction because correctly identifying customers who are likely to churn is more important than maximizing overall prediction accuracy.

Therefore, the primary observations were based on Precision, Recall, and F1-Score.

The models achieved moderate precision and recall values. However, the recall scores were relatively low, with most models identifying only about 50–56% of the actual churners. This indicates that approximately half of the customers who actually churned were incorrectly classified as non-churners (False Negatives).

This behavior is expected because the dataset is imbalanced, with non-churning customers significantly outnumbering churning customers. As a result, the models become biased toward predicting the majority class, leading to high overall accuracy but poor identification of minority-class (churn) customers.

Since missing potential churners can result in customer loss and reduced revenue, improving recall became a priority. To address this issue, SMOTE (Synthetic Minority Oversampling Technique) was applied to balance the training data before retraining the models.



Models After Applying SMOTE(Models without hyperparameter tuning)

| Model               |   Accuracy |  Precision |     Recall |   F1-Score |    ROC-AUC |
| ------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| Voting Classifier   |     0.7534 |     0.5250 |     0.7567 |     0.6199 |     0.8294 |
| SVC                 |     0.7520 |     0.5235 |     0.7433 |     0.6144 |     0.8086 |
| Gradient Boosting   |     0.7669 |     0.5502 |     0.6738 |     0.6058 |     0.8331 |
| Logistic Regression |     0.7292 |     0.4940 |     0.7754 |     0.6035 |     0.8322 |
| Random Forest       |     0.7598 |     0.5390 |     0.6658 |     0.5957 |     0.8289 |
| KNN                 |     0.7114 |     0.4736 |     0.7674 |     0.5857 |     0.7890 |
| XGBoost             |     0.7711 |     0.5691 |     0.5722 |     0.5707 |     0.8180 |
| Decision Tree       |     0.7434 |     0.5141 |     0.6337 |     0.5677 |     0.7591 |

To address the class imbalance observed in the original dataset, SMOTE (Synthetic Minority Oversampling Technique) was applied to the training data. SMOTE generates synthetic samples for the minority class (customers who churn), enabling the models to learn a more balanced representation of both classes during training.

After applying SMOTE, recall improved significantly across most models, indicating that the models became much more effective at identifying customers who were actually likely to churn. In several models, recall increased from approximately 50–56% to 65–77%, substantially reducing the number of false negatives.

Although precision remained relatively moderate (around 50–57%), this behavior is expected. Increasing the model's ability to detect more churners often results in a higher number of false positive predictions, creating a trade-off between precision and recall.

As a result of the improved recall, the F1 Score also increased, demonstrating a better balance between correctly identifying churners and minimizing incorrect churn predictions. Since customer churn prediction prioritizes identifying potential churners over simply maximizing overall accuracy, the SMOTE-trained models provide a more suitable solution for this business problem.

From a business perspective, correctly identifying a customer who is likely to churn is generally more valuable than occasionally targeting a loyal customer with a retention offer. Therefore, the improvement in recall after applying SMOTE makes the models more practical for customer retention strategies, despite the slight reduction in precision.

Models Comparision After Hyperparameter tuning

| Model             | Accuracy | Precision | Recall | F1 Score |
| ----------------- | -------- | --------- | ------ | -------- |
| Random Forest     | 0.7441   | 0.5125    | 0.7674 | 0.6146   |
| Gradient Boosting | 0.7292   | 0.4941    | 0.7781 | 0.6044   |
| XGBoost           | 0.7285   | 0.4932    | 0.7781 | 0.6037   |
| KNN               | 0.6901   | 0.4553    | 0.8449 | 0.5918   |
| Decision Tree     | 0.6375   | 0.4137    | 0.8717 | 0.5611   |

Tuned Model Inference

Since the dataset is imbalanced and the business objective is to identify potential churners, Recall is considered a more important metric than Accuracy. A model with high recall is able to correctly identify a larger proportion of actual churners, thereby reducing the number of customers who are incorrectly classified as non-churners.

However, recall alone is not sufficient for model selection. A model can achieve a high recall by predicting a large number of customers as churners, which often leads to a decrease in Precision due to an increase in false positives.

This behaviour is evident in the Decision Tree model. Although it achieves the highest recall (87.17%), its precision is considerably lower (41.37%). This indicates that the model predicts many customers as churners, including a significant number of customers who are actually non-churners. In other words, the decision boundaries learned by the Decision Tree are overly aggressive toward the positive class, resulting in a high false positive rate.

The Random Forest model provides a better balance between precision and recall. While its recall (76.74%) is slightly lower than that of the Decision Tree, it achieves a substantially higher precision (51.25%), resulting in the highest F1-score (0.6146) among all tuned models. This demonstrates that Random Forest is able to identify a large proportion of actual churners while producing fewer false positive predictions.

Therefore, Random Forest was selected as the final model, as it offers the best trade-off between correctly identifying churners and minimizing unnecessary interventions on customers who are unlikely to churn.

## Hyper Parameter Tuning
Objective
## Hyperparameter Tuning

After evaluating the baseline models and analyzing the impact of SMOTE on class imbalance, hyperparameter tuning was performed to optimize each model's performance.

Instead of tuning a single algorithm, representative models from different machine learning paradigms were optimized. This allows a fair comparison between different learning strategies and helps identify the algorithm that best fits the customer churn prediction problem.

Tuned models
## Tuned Models

The following algorithms were selected for hyperparameter optimization:

| Model | Learning Strategy |
|--------|-------------------|
| Decision Tree | Tree-based learning |
| Random Forest | Bagging ensemble |
| Gradient Boosting | Boosting ensemble |
| XGBoost | Gradient boosting with optimized split gain |
| K-Nearest Neighbors | Distance-based learning |

## Hyperparameters Optimized

Different hyperparameters were optimized depending on the characteristics of each algorithm.


Hyperparameters Optimized

- Tree depth (`max_depth`)
- Number of estimators (`n_estimators`)
- Minimum samples required for splitting (`min_samples_split`)
- Minimum samples per leaf (`min_samples_leaf`)
- Learning rate (`learning_rate`)
- Number of neighbors (`n_neighbors`)
- Feature selection strategy (`max_features`)
- Sampling ratio (`subsample`)

## Key Findings
The customer churn dataset exhibited a significant class imbalance, causing baseline models to achieve reasonable accuracy while failing to correctly identify a large proportion of actual churners.
Initial model evaluation showed that accuracy alone was not sufficient for this business problem. Since incorrectly classifying a churning customer as a non-churner can result in customer loss, greater emphasis was placed on Precision, Recall, and F1-score.
Baseline models achieved moderate precision but relatively low recall, indicating that nearly half of the actual churning customers were being misclassified as non-churners.
Applying SMOTE (Synthetic Minority Oversampling Technique) significantly improved the recall of all models by generating synthetic samples for the minority class, enabling the algorithms to better learn churn patterns. This improvement also resulted in higher F1-scores, although precision decreased slightly due to the increase in positive predictions.
Hyperparameter tuning further optimized model performance by improving the balance between precision and recall rather than maximizing a single evaluation metric.
Although the Decision Tree achieved one of the highest recall values after tuning, its comparatively lower precision indicated that the decision boundary was overly biased toward predicting customers as churners, resulting in a larger number of false positives.
The Random Forest Classifier demonstrated the best overall performance by maintaining a strong balance between precision and recall while achieving the highest F1-score among the tuned models, making it the most suitable model for customer churn prediction.
A complete end-to-end machine learning pipeline was developed, including data preprocessing, feature engineering, handling class imbalance using SMOTE, model comparison, hyperparameter tuning, model persistence, and deployment through a Streamlit web application for real-time predictions.

## Streamlit Application

To make the trained model easily accessible, a Streamlit-based web application was developed. The interface allows users to enter customer information through an interactive form and instantly receive a churn prediction generated by the trained Random Forest model.

The application was designed to simulate a real-world business scenario where customer information is available in the company's database. Once the required customer attributes are provided, the application performs the necessary preprocessing using the same pipeline employed during model training, ensuring consistency between training and inference.

![alt text](images/ui_images/model_prediction_ui.png)

## Running the Application

To run this project locally:

1. Clone the repository
git clone https://github.com/sitharthan006/Customer-Churn-Prediction-ML.git


2. Navigate to the project directory

3. Install dependencies
pip install -r requirements.txt

4. Run the Streamlit application
streamlit run app/streamlit_app.py

The application will open in your browser where you can input house features and get price predictions.


## Future Improvements

• Deploy the application on Streamlit Cloud
• Integrate SHAP for model explainability
• Experiment with deep learning models
• Add customer retention recommendation system

## Technologies used

-Python 
-Pandas
-NumPy
-Matplotlib
-Seaborn
-Scikit-learn
-XGBoost
-SMOTE
-Streamlit
-Joblib
