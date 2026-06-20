import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from imblearn.pipeline import Pipeline
import joblib
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,recall_score,precision_score,roc_auc_score,roc_curve
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler,LabelEncoder
from sklearn.compose import ColumnTransformer
import json
df=pd.read_csv("data/processed_data/processed_data.csv")

x=df.drop("Churn",axis=1)
y=df["Churn"]

x["SeniorCitizen"]=x["SeniorCitizen"].astype("object")

#train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

# encoding traget
encoder=LabelEncoder()
y_train=encoder.fit_transform(y_train)
y_test=encoder.transform(y_test)

#data types of the columns
num_cols=x.select_dtypes(include=["int64","float64"]).columns.to_list()
cat_cols=x.select_dtypes(include=["object","category"]).columns.to_list()

#ordinal and nominal categorical column
ord_cat_cols=["tenure_group"]
nom_cat_cols=[col for col in cat_cols if col not in ord_cat_cols]

ord_cat_vals=[['0-1yr', '1-2yr', '2-4yr', '4+yr']]

#ColumnTransformer

preprocessor=ColumnTransformer(transformers=[
    ("standardScaler",StandardScaler(),num_cols),
    ("nominal_encoder",OneHotEncoder(sparse_output=False,handle_unknown="ignore"),nom_cat_cols),
    ("ordinal_encoder",OrdinalEncoder(categories=ord_cat_vals,handle_unknown="use_encoded_value",unknown_value=-1),ord_cat_cols)
],remainder="passthrough")

#decision tree
d_t=DecisionTreeClassifier(random_state=42)
#random forest
rf=RandomForestClassifier(random_state=42)
#gradient boosting
gb=GradientBoostingClassifier(random_state=42)
#xgboosting
xgb=XGBClassifier(random_state=42)
#kneighbors
knn=KNeighborsClassifier(n_neighbors=3)

models=[d_t,rf,gb,xgb,knn]

def pipe(models):
    pipe_model={}
    for model in models:
        model_name=model.__class__.__name__
        trained_model=Pipeline(steps=[
            ("preprocessor",preprocessor),
            ("smote",SMOTE(random_state=42)),
            ("model",model)
        ])
        pipe_model[model_name]=trained_model

    return pipe_model

piped_model=pipe(models)

def tuning(model,param_grid,x_train,y_train,cv=5,problem_type="classification",methods="GridSearchCV",n_iter=10):
    if methods=="GridSearchCV":
        if problem_type=="regression":
            grid_search=GridSearchCV(estimator=model,param_grid=param_grid,cv=cv,scoring="r2",n_jobs=-1)
            grid_search.fit(x_train,y_train)
            return grid_search.best_params_,grid_search.best_score_,grid_search.best_estimator_
        elif problem_type=="classification":
            grid_search=GridSearchCV(estimator=model,param_grid=param_grid,cv=cv,scoring="recall",n_jobs=-1)
            grid_search.fit(x_train,y_train)
            return grid_search.best_params_,grid_search.best_score_,grid_search.best_estimator_
        else:
            raise ValueError("Invalid type. Please choose either 'regression' or 'classification'.")

    elif methods=="RandomizedSearchCV":
        if problem_type=="regression":
            randomized_search=RandomizedSearchCV(estimator=model,n_iter=n_iter,param_distributions=param_grid,cv=cv,scoring="r2",n_jobs=-1,random_state=42)
            randomized_search.fit(x_train,y_train)
            return randomized_search.best_params_,randomized_search.best_score_,randomized_search.best_estimator_
        elif problem_type=="classification":
            randomized_search=RandomizedSearchCV(estimator=model,n_iter=n_iter,param_distributions=param_grid,cv=cv,scoring="recall",n_jobs=-1,random_state=42)
            randomized_search.fit(x_train,y_train)
            return randomized_search.best_params_,randomized_search.best_score_,randomized_search.best_estimator_
        else:
            raise ValueError("Invalid type. Please choose either 'regression' or 'classification'.")
    
    
    else:
        raise ValueError("Invalid method. Please choose either 'GridSearchCV' or 'RandomizedSearchCV'.")


#Decision Tree regressor Hyperparameters
dt_params = {
    "model__max_depth": [3, 5, 10, 15, 20, None],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", "log2", None]
}


#Random Forest regressor Hyperparameters
rf_params = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [5, 10, 15, 20, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"]
}

#Gradient Boosting regressor Hyperparameters
gb_params = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
    "model__max_depth": [3, 5, 7],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__subsample": [0.8, 0.9, 1.0]
}

#XGBoost regressor Hypperparameters
xgb_params = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
    "model__max_depth": [3, 5, 7, 9],
    "model__subsample": [0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.8, 0.9, 1.0],
    "model__gamma": [0, 0.1, 0.2]
}

knn_params={
    "model__n_neighbors":[2,3,5,10,20]
}

d_tree_best_params,d_tree_best_score,d_tree_best_estimator=tuning(piped_model["DecisionTreeClassifier"],dt_params,x_train,y_train,cv=5,methods='GridSearchCV',problem_type='classification')

rf_best_params,rf_best_score,rf_best_estimator=tuning(piped_model["RandomForestClassifier"],rf_params,x_train,y_train,cv=5,methods='GridSearchCV',problem_type='classification')

gb_best_params,gb_best_score,gb_best_estimator=tuning(piped_model["GradientBoostingClassifier"],gb_params,x_train,y_train,cv=5,methods='GridSearchCV',problem_type='classification')

xgb_best_params,xgb_best_score,xgb_best_estimator=tuning(piped_model["XGBClassifier"],xgb_params,x_train,y_train,cv=5,methods='GridSearchCV',problem_type='classification')


knn_best_params,knn_best_score,knn_best_estimator=tuning(piped_model["KNeighborsClassifier"],knn_params,x_train,y_train,cv=5,methods='GridSearchCV',problem_type='classification')

print("Best parameters for Decision Tree classifier:", d_tree_best_params)
print("Best score for Decision Tree classifier:", d_tree_best_score)


print("Best parameters for Random Forest classifier:", rf_best_params)
print("Best score for Random Forest classifier:", rf_best_score)
print("Best Estimator for Random Forest classifier:", rf_best_estimator)

print("Best parameters for Gradient Boosting classifier:", gb_best_params)
print("Best score for Gradient Boosting classifier:", gb_best_score)
print("Best Estimator for Gradient Boosting classifier:",gb_best_estimator)

print("Best parameters for XGBoost classifier:", xgb_best_params)
print("Best score for XGBoost classifier:", xgb_best_score)
print("Best Estimator for XGBoost classifier:", xgb_best_estimator)

print("Best parameters for knn classifier:", knn_best_params)
print("Best score for knn classifier:", knn_best_score)
print("Best Estimator for knn classifier:", knn_best_estimator)

results={
    "Decision Tree Classifier":{
        "Best Parameters": d_tree_best_params,
},
    "Random Forest Classifier":{
        "Best Parameters": rf_best_params,
},
    "Gradient Classifier":{
        "Best Parameters":gb_best_params
    },
    "XGBoosting Classifier":{
            "Best Parameters":xgb_best_params
    },
    "KNeighbors Classifier":{
        "Best Parameters":knn_best_params
    }

}


with open("models/best_params.json", "w") as f:
    json.dump(results, f, indent=4)
    