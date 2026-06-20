import pandas as pd
import numpy as np


#load dataset
df=pd.read_csv("data/raw_data/Telco-Customer-Churn.csv")


df.drop(columns=["customerID"],inplace=True)

df['TotalCharges']=pd.to_numeric(df["TotalCharges"],errors='coerce')

# handle null values
df=df.dropna(subset=['TotalCharges'])

#Feature construction
df["tenure_group"] = pd.cut(df["tenure"], bins=[0, 12, 24, 48, 72], labels=["0-1yr", "1-2yr", "2-4yr", "4+yr"])

services=["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
df['TotalServices']=(df[services].replace({"Yes":1,"No":0,"No internet service":0,"No phone service":0}).sum(axis=1))

df['AverageCharges']=df['TotalCharges']/df['tenure']


#load_processed_data

df.to_csv("data/processed_data/processed_data.csv",index=False)
