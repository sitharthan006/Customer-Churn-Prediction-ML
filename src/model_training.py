import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier,RandomForestClassifier,VotingClassifier,BaggingClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler,LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,recall_score,precision_score,roc_auc_score,roc_curve
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import KNeighborsClassifier


df=pd.read_csv('data/processed_data/processed_data.csv')


x=df.drop(columns=["Churn"])
y=df["Churn"]

x["SeniorCitizen"]=x["SeniorCitizen"].astype("object")

#train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

encoder=LabelEncoder()
y_train=encoder.fit_transform(y_train)
y_test=encoder.transform(y_test)

#data_type of the coulmn
cat_cols=x.select_dtypes(include=["object","category"]).columns.to_list()
num_cols=x.select_dtypes(include=["int64","float64"]).columns.to_list()



#ordinal and nominal categorical column
ord_cat_cols=["tenure_group"]
nom_cat_cols=[col for col in cat_cols if col not in ord_cat_cols]


ord_cat_vals=[['0-1yr', '1-2yr', '2-4yr', '4+yr']#tenure_group
]

#column transformer              
preprocessor=ColumnTransformer(transformers=[
    ("standard_scaler",StandardScaler(),num_cols),
    ("nominal_encoder",OneHotEncoder(sparse_output=False,handle_unknown="ignore"),nom_cat_cols),
    ("ordinal_encoder",OrdinalEncoder(categories=ord_cat_vals,handle_unknown="use_encoded_value",unknown_value=-1),ord_cat_cols)
    
],remainder="passthrough")

#logistic regression

lr=LogisticRegression()


# KNN

knn=KNeighborsClassifier(n_neighbors=10)

# Support Vector Classifier

svc=SVC(probability=True)


# Decision Tree Classifier

d_tree=DecisionTreeClassifier(max_depth=10,random_state=42)


#Random Forest Classifier

rf=RandomForestClassifier(n_estimators=100,max_depth=10,random_state=42)

#Gradinet Boosting Classifier

gb=GradientBoostingClassifier(n_estimators=100,random_state=42)

#XGBoost
xgb=XGBClassifier(n_estimators=100,max_depth=5,eval_metric="logloss",random_state=42)

#Voting Classifier
vot_estimators=[("lr",lr),("knn",knn),("rf",rf),("gb",gb)]
voting=VotingClassifier(estimators=vot_estimators,voting="soft")

#model training
def train_models(models,x_train,y_train,x_test):
    trained_models={}
    predictions={}
    for model in models:
        
        pipeline=Pipeline(steps=[
            ("preprocessor",preprocessor),
            ("model",model)
        ])
        pipeline.fit(x_train,y_train)
        model_name=model.__class__.__name__
        trained_models[model_name]=pipeline
        predictions[model_name]=pipeline.predict(x_test)
        joblib.dump(pipeline,f"models/base_models/{model_name}.pkl")
    return trained_models,predictions

models=[lr,knn,svc,d_tree,rf,gb,voting,xgb]

trained_models,predictions=train_models(models=models,x_train=x_train,y_train=y_train,x_test=x_test)

#metrics calculation
def metrics(trained_models,predictions,y_test,x_test):
    accuracy={}
    precision={}
    recall={}
    f1={}
    confusion_mat={}
    roc_auc={}
    for model_name in trained_models:
        y_pred=predictions[model_name]
        accuracy[model_name]=accuracy_score(y_test,y_pred)
        precision[model_name]=precision_score(y_test,y_pred)
        recall[model_name]=recall_score(y_test,y_pred)
        f1[model_name]=f1_score(y_test,y_pred)
        confusion_mat[model_name]=confusion_matrix(y_test,y_pred)
        y_prob = trained_models[model_name].predict_proba(x_test)[:,1]
        roc_auc[model_name] = roc_auc_score(y_test, y_prob)

    return accuracy,precision,recall,f1,confusion_mat,roc_auc
        


accuracy,precision,recall,f1,confusion_mat,roc_auc=metrics(trained_models=trained_models,predictions=predictions,y_test=y_test,x_test=x_test)

#result before oversampling (baseline)
result1=pd.DataFrame({
    "Accuracy":accuracy,
    "Precision":precision,
    "Recall":recall,
    "F1_score":f1,
    "ROC_AUC":roc_auc
    })

result1=result1.sort_values(by="F1_score",ascending=False)
result1.to_csv("reports/base_model_comparison.csv",index=True)

#Oversampling using SMOTE
x_train_preprocessed=preprocessor.fit_transform(x_train)
x_test_preprocessed=preprocessor.transform(x_test)

smote=SMOTE(random_state=42)
x_train_smote,y_train_smote=smote.fit_resample(x_train_preprocessed,y_train)

#smote model training
def smote_train_models(models,x_train_smote,y_train_smote,x_test_preprocessed):
    smote_trained_models={}
    predictions_smote={}
    for model in models:
        
        model.fit(x_train_smote,y_train_smote)
        model_name=model.__class__.__name__
        smote_trained_models[model_name]=model
        predictions_smote[model_name]=model.predict(x_test_preprocessed)
        joblib.dump(model,f"models/smote_models/{model_name}.pkl")
    return smote_trained_models,predictions_smote

smote_trained_models,predictions_smote=smote_train_models(models=models,x_train_smote=x_train_smote,y_train_smote=y_train_smote,x_test_preprocessed=x_test_preprocessed)

#metrics calculation smote
def metrics_smote(smote_trained_models,predictions_smote,y_test,x_test_preprocessed):
    smote_accuracy={}
    smote_precision={}
    smote_recall={}
    smote_f1={}
    smote_confusion_mat={}
    smote_roc_auc={}
    for model_name in smote_trained_models:
        y_pred=predictions_smote[model_name]
        smote_accuracy[model_name]=accuracy_score(y_test,y_pred)
        smote_precision[model_name]=precision_score(y_test,y_pred)
        smote_recall[model_name]=recall_score(y_test,y_pred)
        smote_f1[model_name]=f1_score(y_test,y_pred)
        smote_confusion_mat[model_name]=confusion_matrix(y_test,y_pred)
        y_prob = smote_trained_models[model_name].predict_proba(x_test_preprocessed)[:,1]
        smote_roc_auc[model_name] = roc_auc_score(y_test, y_prob)

    return smote_accuracy,smote_precision,smote_recall,smote_f1,smote_confusion_mat,smote_roc_auc
        


smote_accuracy,smote_precision,smote_recall,smote_f1,smote_confusion_mat,smote_roc_auc=metrics_smote(smote_trained_models=smote_trained_models,predictions_smote=predictions_smote,y_test=y_test,x_test_preprocessed=x_test_preprocessed)

#result after oversampling (smote)
result2=pd.DataFrame({
    "Accuracy":smote_accuracy,
    "Precision":smote_precision,
    "Recall":smote_recall,
    "F1_score":smote_f1,
    "ROC_AUC":smote_roc_auc
    })

result2=result2.sort_values(by="F1_score",ascending=False)
result2.to_csv("reports/smote_model_comparison.csv",index=True)
