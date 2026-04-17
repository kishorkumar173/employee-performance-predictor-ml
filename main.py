# -----------------------------
# IMPORTS
# -----------------------------
import pandas as pd
import seaborn as sns

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/employee_data.csv")

# Rename target
df.rename(columns={"PerformanceRating": "performance"}, inplace=True)

# Drop useless columns
df.drop([
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18",
    "PercentSalaryHike"   # 🔥 REMOVE LEAKAGE
], axis=1, inplace=True)

# -----------------------------
# CLEANING
# -----------------------------
df.drop_duplicates(inplace=True)

print("Missing values:\n", df.isnull().sum())

# -----------------------------
# ENCODING
# -----------------------------
df = pd.get_dummies(df, drop_first=True)

print("Data after encoding:", df.shape)

# -----------------------------
# SPLIT DATA
# -----------------------------
from sklearn.model_selection import train_test_split

X = df.drop("performance", axis=1)
import joblib

joblib.dump(X.columns, "models/columns.pkl")
y = df["performance"]
print("\nClass Distribution:\n", y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
from sklearn.utils import resample
import pandas as pd

# Combine X and y
train_data = pd.concat([X_train, y_train], axis=1)

# Separate classes
class_3 = train_data[train_data['performance'] == 3]
class_4 = train_data[train_data['performance'] == 4]

# Upsample minority class (4)
class_4_upsampled = resample(class_4,
                            replace=True,
                            n_samples=len(class_3),
                            random_state=42)

# Combine again
train_balanced = pd.concat([class_3, class_4_upsampled])

# Split again
X_train = train_balanced.drop('performance', axis=1)
y_train = train_balanced['performance']
# -----------------------------
# MODEL
# -----------------------------
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(class_weight='balanced', max_depth=5, random_state=42)
model.fit(X_train, y_train)
import joblib
joblib.dump(model, "models/model.pkl")

# -----------------------------
# PREDICTION
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# EVALUATION
# -----------------------------
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------
import matplotlib.pyplot as plt
import pandas as pd

importance = model.feature_importances_
features = X.columns

feat_imp = pd.Series(importance, index=features).sort_values(ascending=False)

print("\nTop 10 Important Features:\n", feat_imp.head(10))

# -----------------------------
# SAVE GRAPH TO OUTPUT FOLDER
# -----------------------------
import os

# Create outputs folder if not exists
os.makedirs("outputs", exist_ok=True)

plt.figure()
feat_imp.head(10).plot(kind='barh')
plt.title("Top 10 Important Features")

# Save graph
plt.savefig("outputs/feature_importance.png")

plt.show()

plt.figure()
sns.countplot(x=y)
plt.title("Performance Distribution")
plt.savefig("outputs/performance_distribution.png")
plt.show()

# -----------------------------
# HEATMAP (FIXED VERSION)
# -----------------------------
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Take only first 15 columns (for clarity)
subset = df.iloc[:, :15]

# Correlation
corr = subset.corr()

plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

# Save image
plt.savefig("outputs/heatmap.png")

plt.show()