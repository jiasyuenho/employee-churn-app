import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

data = pd.read_csv("HR_comma_sep.csv")

le_salary = LabelEncoder()
le_dept = LabelEncoder()
data["salary"] = le_salary.fit_transform(data["salary"])
data["Departments"] = le_dept.fit_transform(data["Departments"])

features = [
    "satisfaction_level", "last_evaluation", "number_project",
    "average_montly_hours", "time_spend_company", "Work_accident",
    "promotion_last_5years", "Departments", "salary"
]
X = data[features]
y = data["left"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model c (momentum applies only to sgd, so it does not affect adam)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=1000,
        activation="relu",
        solver="adam",
        learning_rate_init=0.005,
        tol=0.0001,
        random_state=5,
        momentum=0.9,
        n_iter_no_change=500
    ))
])

pipeline.fit(X_train, y_train)
print(f"Test Accuracy: {pipeline.score(X_test, y_test) * 100:.2f}%")

joblib.dump({
    "model": pipeline,
    "dept_classes": list(le_dept.classes_),
    "salary_classes": list(le_salary.classes_)
}, "churn_model.pkl")
print("Saved churn_model.pkl")