import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import joblib


df=pd.read_csv("C:/Users/Shravani/Documents/Iris_Project/Iris.csv")
print(df.head())
print(df.tail())
print(df.describe())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum()) 

print("Before removing duplicates:", df.shape)
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)

#pairplots
sns.pairplot(df, hue="Species")   # hue adds color by species
plt.show()

#histogram
df.hist(figsize=(10, 8), bins=20, color='skyblue', edgecolor='black')
plt.suptitle("Feature Distributions", fontsize=16)
plt.show()

#scatterplot
sns.scatterplot(x="SepalLengthCm",  y="SepalWidthCm", hue="Species",data=df,  palette="Set1")
plt.title("Sepal Length vs Sepal Width")
plt.tight_layout()
plt.show()

#scatterplot
sns.scatterplot(x="PetalLengthCm", y="PetalWidthCm", hue="Species",  data=df, palette="Set2")
plt.title("Petal Length vs Petal Width")
plt.show()

#IQR METHOD FOR HANDLING THE OUTLIER!
Q1 = df["SepalWidthCm"].quantile(0.25)
Q3 = df["SepalWidthCm"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
df = df[(df["SepalWidthCm"] >= lower) & (df["SepalWidthCm"] <= upper)]
print(df.shape)  #(143, 5)

#train -test split
X = df.drop("Species", axis=1)
y = df["Species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
joblib.dump(scaler,"scaler.pkl") #saves the scalerfiles

#knn model
knn=KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train,y_train)
y_pred=knn.predict(X_test)#predict y

#evalute
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=knn.classes_, yticklabels=knn.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (KNN)")
plt.show()
joblib.dump(knn,"iris_model.pkl")
print("Model is saved as iris_model.pkl")

#other models
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC()
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.2f}")

#compare plots
plt.bar(results.keys(), results.values(), color="purple")
plt.ylabel("Accuracy")
plt.title("Model Comparison on Iris Dataset")


plt.show()
#save the best model
best_model = max(results, key=results.get)
print("Best model is:", best_model)
joblib.dump(models[best_model], "iris_model.pkl")


# ========= Hyperparameter tuning for SVM (GridSearchCV) =========
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import joblib
import os

# ASSUMPTION: X_train_scaled, X_test_scaled, y_train, y_test, X, y already exist
# If not, make sure to include preprocessing steps earlier in this file.

# --- Parameter grid (can shrink if GridSearchCV feels slow) ---
param_grid = {
    "C": [0.1, 1, 10],
    "kernel": ["rbf", "linear"],
    "gamma": ["scale", "auto"]
}

svm = SVC()

# --- Grid Search ---
grid = GridSearchCV(svm, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

print("Best Parameters (GridSearchCV):", grid.best_params_)
print("Best CV Accuracy:", grid.best_score_)

best_svm = grid.best_estimator_

# --- Evaluate on test set ---
y_pred = best_svm.predict(X_test)
tuned_test_acc = accuracy_score(y_test, y_pred)
print("Tuned SVM Test Accuracy:", tuned_test_acc)
print("Classification Report:\n", classification_report(y_test, y_pred))

# --- Save all grid results for your report ---
pd.DataFrame(grid.cv_results_).sort_values("rank_test_score").to_csv("svm_grid_results.csv", index=False)

# ========= Optional: RandomizedSearchCV if GridSearchCV is too slow =========
# from scipy.stats import expon
# param_dist = {"C": expon(scale=10), "gamma": ["scale", "auto"], "kernel": ["rbf","linear"]}
# rand = RandomizedSearchCV(SVC(), param_dist, n_iter=20, cv=5, scoring="accuracy", n_jobs=-1, random_state=42)
# rand.fit(X_train_scaled, y_train)
# best_svm = rand.best_estimator_


# ========= Compare with previously saved model =========
prev_model_path = "iris_model.pkl"
overwrite = False  # set True if you want to overwrite without comparing

if os.path.exists(prev_model_path):
    prev_model = joblib.load(prev_model_path)
    prev_acc = accuracy_score(y_test, prev_model.predict(X_test))
    print(f"Previously saved model Test Accuracy: {prev_acc:.4f}")
    print(f"Tuned SVM Test Accuracy: {tuned_test_acc:.4f}")
    if tuned_test_acc >= prev_acc or overwrite:
        joblib.dump(best_svm, prev_model_path)
        print("✅ Saved tuned model to iris_model.pkl (overwritten).")
    else:
        print("⚠️ Tuned model did not beat previous one. Keeping old iris_model.pkl.")
else:
    joblib.dump(best_svm, prev_model_path)
    print("✅ No previous model found — saved tuned model as iris_model.pkl.")


# ========= PCA (2D Visualization) =========
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Scale full dataset with the same scaler you saved earlier
scaler = joblib.load("scaler.pkl")   # load fitted scaler
X_scaled_all = scaler.transform(X)   # X = full feature set (no Species column)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled_all)

df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_pca["Species"] = y.values  # align labels

plt.figure(figsize=(8,6))
sns.scatterplot(x="PC1", y="PC2", hue="Species", data=df_pca, s=80, palette="Set1")
plt.title("PCA - Iris Dataset (2D Visualization)")
plt.savefig("iris_pca_2d.png", dpi=200)
plt.show()

print("Explained Variance Ratio:", pca.explained_variance_ratio_)

