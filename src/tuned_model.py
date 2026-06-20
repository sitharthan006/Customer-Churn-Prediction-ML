import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,OrdinalEncoder,StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import joblib
from sklearn.compose import ColumnTransformer


df=pd.read_csv("data/processed_data/processed_data.csv")

x=df.drop(["Churn"],axis=1)
y=df["Churn"]
x["SeniorCitizen"]=x["SeniorCitizen"].astype("object")
encoder=LabelEncoder()

#train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#encoding target columns

y_train=encoder.fit_transform(y_train)
y_test=encoder.transform(y_test)

#datatypes of the columns

num_cols=x.select_dtypes(include=["int","float"]).columns.to_list()
cat_cols=x.select_dtypes(include=["object","category"]).columns.to_list()

ord_cat_cols=["tenure_group"]
nom_cat_cols=[col for col in cat_cols if col not in ord_cat_cols]

ord_cat_vals=[['0-1yr', '1-2yr', '2-4yr', '4+yr']]

preprocessor=ColumnTransformer(transformers=[
    ("standardscaler",StandardScaler(),num_cols),
    ("ordinal encoder",OrdinalEncoder(categories=ord_cat_vals,handle_unknown="use_encoded_value",unknown_value=-1),ord_cat_cols),
    ("nominla encoder",OneHotEncoder(sparse_output=False,handle_unknown="ignore"),nom_cat_cols)
],remainder="passthrough")

#models
#DecisionTreeClassifier
d_t=DecisionTreeClassifier( max_depth=3,max_features="log2",min_samples_leaf=1,min_samples_split=2)

#RandomForesrtClassifier
rf=RandomForestClassifier(max_depth=5,max_features="sqrt",min_samples_leaf=2,min_samples_split=10,n_estimators=200)

#GradientBoostingClassifier
gb=GradientBoostingClassifier(learning_rate=0.01,max_depth=3,min_samples_leaf=1,min_samples_split=2,n_estimators=100,subsample=0.8)

#XGBClassifier
xgb=XGBClassifier(colsample_bytree=1.0,gamma=0,learning_rate=0.01,max_depth=3,n_estimators=100,subsample=0.9)

#KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=20)

def train_models(models,x_train,y_train,x_test):
    trained_models={}
    predictions={}
    for model in models:
        model_name=model.__class__.__name__
        pipeline=Pipeline(steps=[
            ("preprocessor",preprocessor),
            ("smote",SMOTE(random_state=42)),
            ("model",model)
        ])
        pipeline.fit(x_train,y_train)
        trained_models[model_name]=pipeline
        predictions[model_name]=pipeline.predict(x_test)
        joblib.dump(pipeline,f"models/tuned_models/{model_name}.pkl")
    return trained_models,predictions

models=[d_t,rf,gb,xgb,knn]

trained_models,predictions=train_models(models=models,x_train=x_train,y_train=y_train,x_test=x_test)

def metrics(trained_models,predictions,y_test):
    accuracy={}
    precision={}
    recall={}
    f1={}
    confusion_mat={}
    for model in trained_models:
        y_pred=predictions[model]
        accuracy[model]=accuracy_score(y_test,y_pred)
        precision[model]=precision_score(y_test,y_pred)
        recall[model]=recall_score(y_test,y_pred)
        f1[model]=f1_score(y_test,y_pred)
        confusion_mat[model]=confusion_matrix(y_test,y_pred)
    return accuracy,precision,recall,f1,confusion_mat

accuracy,precision,recall,f1,confusion_mat=metrics(trained_models=trained_models,predictions=predictions,y_test=y_test)


#result 
result=pd.DataFrame({
    "Accuracy":accuracy,
    "Precision":precision,
    "Recall":recall,
    "F1_score":f1
    })
result=result.sort_values(by="F1_score",ascending=False)
result.to_csv("reports/tuned_model_comparison.csv",index=True)
