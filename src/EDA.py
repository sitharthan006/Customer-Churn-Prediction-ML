import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("data/processed_data/processed_data.csv")

#numrical columns visualization

sns.boxplot(data=df,x="Churn",y='tenure')
plt.savefig("images/eda_images/tenure.png")
plt.close()

sns.boxplot(data=df,x="Churn",y='MonthlyCharges')
plt.savefig("images/eda_images/MonthlyCharges.png")
plt.close()

sns.boxplot(data=df,x="Churn",y='TotalCharges')
plt.savefig("images/eda_images/TotalCharges.png")
plt.close()

sns.boxplot(data=df,x="Churn",y='AverageCharges')
plt.savefig("images/eda_images/AverageCharges.png")
plt.close()

num_cols = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TotalServices",
    "AverageCharges"
]

plt.figure(figsize=(6,4))
sns.heatmap(df[num_cols].corr(),annot=True,cmap="coolwarm")
plt.tight_layout()
plt.savefig("images/eda_images/correlation.png")
plt.close()

#categorical columns

def viz(df,cols):
    for col in cols:
        plt.figure(figsize=(7,4))
        sns.countplot(data=df,x=col,hue="Churn")
        plt.xticks(rotation=90)
        plt.title(f"{col} vs Churn")
        plt.tight_layout()
        plt.savefig(f"images/eda_images/{col}.png")
        plt.close()

cat_cols = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

viz(df=df,cols=cat_cols)

plt.figure(figsize=(5,4))
sns.countplot(data=df, x="Churn")
plt.title("Churn Distribution")
plt.savefig("images/eda_images/ChurnDistribution.png")
plt.close()