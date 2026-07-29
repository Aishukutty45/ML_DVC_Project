import pandas as pd
import yaml
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/iris.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["train"]["test_size"],
    random_state=params["train"]["random_state"]
)

mlflow.set_experiment("Iris Dataset")
mlflow.start_run()

model = RandomForestClassifier()

model.fit(X_train, y_train)

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

mlflow.log_param("test_size", params["train"]["test_size"])
mlflow.log_param("random_state", params["train"]["random_state"])
mlflow.log_metric("accuracy", acc)

joblib.dump(model, "model/model.pkl")

mlflow.sklearn.log_model(model, "RandomForestModel")

mlflow.end_run()

print("Accuracy:", acc)