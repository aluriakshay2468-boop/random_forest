import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,classification_report
data={
    "income":[5,6,4,8,9,6,9,7,5,6],
    "creditscore":[720,700,690,750,800,840,735,800,678,876],
    "loanamount":[10,7,9,5,7,8,4,7,8,9],
    "employment":['salaried','self-emp','unemployed','salaried','salaried','self-emp','unemployed','salaried','self-emp','unemployed'],
    "loanstatus":['yes','no','yes','yes','no','yes','no','yes','yes','no']
}
#convert above info into the table form
df=pd.DataFrame(data)
print(df.head) 
le_emp=LabelEncoder()
le_target=LabelEncoder()
df['employment']=le_emp.fit_transform(df['employment'])
df['loanstatus']=le_target.fit_transform(df["loanstatus"])
print("data set after transformation\n",df)

#SPLIT DATASET AS PER THE SUPERVISED LEARNING
#WHERE INPUT FEATURES(x) ARE DIFFERENT FROM TARGET LABEL
x=df[['income','creditscore','loanamount','employment']]

y=df['loanstatus']
print("input features\n",x)
print("target labelled column\n",y)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.4)
print(x_train.shape)
print(x_test.shape)
print(y_test.shape)
print(y_train.shape)

#CREATE RANDOM FROEST MODEAL USING BUILDIN CLASS

model=RandomForestClassifier(n_estimators=100,criterion='gini')
#TRAIN MODEL
model.fit(x_train,y_train)
print("RANDOM FOREST MODEL IS SUCCESSFULLY TRAINED")

#PREDICT MODEL ACCURACY BY PASSING 40% sample as test data

y_pred=model.predict(x_test)

#print confusion matrix

print("CONFUSION MATRIX:\n",confusion_matrix(y_test,y_pred))