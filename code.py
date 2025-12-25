import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import kagglehub

# Download latest version
path = kagglehub.dataset_download("adilshamim8/education-and-career-success")

print("Path to dataset files:", path)

import os
import pandas as pd

csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]

if csv_files:
    print(f"Found the following CSV files in '{path}':\n{csv_files}")
    for csv_file in csv_files:
        file_path = os.path.join(path, csv_file)
        print(f"\nLoading and displaying head of '{csv_file}':")
        try:
            df = pd.read_csv(file_path)
            display(df.head())
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")
elif not os.path.exists(path):
    print(f"The directory '{path}' does not exist.")
else:
    print(f"No CSV files found in '{path}'.")

target_col = "Starting_Salary"

numerical_features = [
    "University_GPA",
    "Internships_Completed",
    "Certifications",
    "Networking_Score"
]

categorical_features = [
    "Field_of_Study"
]

# Drop rows with missing values in selected columns
df = df.dropna(subset=numerical_features + categorical_features + [target_col])

# Split X and y
X = df[numerical_features + categorical_features]
y = df[target_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Preprocessing
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Regression model
model = LinearRegression()

# Pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("regressor", model)
    ]
)

# Train model
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R² Score:", r2_score(y_test, y_pred))

import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', lw=2)
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Starting Salary")
plt.show()

# Get numerical feature names
num_features = numerical_features

# Get categorical feature names after OneHotEncoding
cat_features = pipeline.named_steps["preprocessing"] \
    .named_transformers_["cat"] \
    .get_feature_names_out(categorical_features)

# Combine all feature names
feature_names = np.concatenate([num_features, cat_features])

coefficients = pipeline.named_steps["regressor"].coef_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Absolute_Effect": np.abs(coefficients)
}).sort_values(by="Absolute_Effect", ascending=False)

print(importance_df)

plt.figure(figsize=(10,6))
plt.barh(
    importance_df["Feature"],
    importance_df["Coefficient"]
)
plt.gca().invert_yaxis()
plt.xlabel("Regression Coefficient")
plt.title("Feature Influence on Starting Salary (Linear Regression)")
plt.show()

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import seaborn as sns

features = [
    "University_GPA",
    "Internships_Completed",
    "Projects_Completed",
    "Certifications",
    "Soft_Skills_Score",
    "Networking_Score"
]

# Drop rows with missing values
df_cluster = df[features].dropna()

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_cluster)


inertia = []
K_range = range(2, 16)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(K_range, inertia, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# Choose k with highest silhouette score
#optimal_k = K_range[np.argmax(sil_scores)]
optimal_k = 4
print("Optimal number of clusters:", optimal_k)

# Fit final K-Means
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df_cluster['Cluster'] = kmeans.fit_predict(X_scaled)

# Analyze cluster centers (in original scale)
cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)
cluster_summary = pd.DataFrame(cluster_centers, columns=features)
cluster_summary['Cluster'] = range(optimal_k)
print("\nCluster Summary (Centroids):")
print(cluster_summary)

plt.figure(figsize=(8,6))
sns.scatterplot(x=X_scaled[:,0], y=X_scaled[:,1], hue=df_cluster['Cluster'], palette="Set2", s=80)
plt.xlabel("Standardized University_GPA")
plt.ylabel("Standardized Internships_Completed")
plt.title("Student Clusters (Example 2D Projection)")
plt.show()

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
sns.scatterplot(
    x=X_pca[:,0],
    y=X_pca[:,1],
    hue=df_cluster['Cluster'],
    palette="tab10",
    s=70
)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Student Persona Clusters (PCA Projection)")
plt.legend(title="Cluster")
plt.show()

features = [
    "University_GPA",
    "Internships_Completed",
    "Projects_Completed",
    "Certifications",
    "Soft_Skills_Score",
    "Networking_Score"
]

cluster_means = df_cluster.groupby("Cluster")[features].mean()

angles = np.linspace(0, 2*np.pi, len(features), endpoint=False).tolist()
angles += angles[:1]

plt.figure(figsize=(12,10))

for cluster in cluster_means.index:
    values = cluster_means.loc[cluster].tolist()
    values += values[:1]
    plt.polar(angles, values, label=f"Cluster {cluster}")

plt.xticks(angles[:-1], features)
plt.title("Student Persona Profiles (Radar Chart)")
plt.legend(bbox_to_anchor=(1.2, 1.05))
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(
    cluster_means,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f"
)
plt.title("Cluster Feature Heatmap")
plt.xlabel("Features")
plt.ylabel("Cluster")
plt.show()

for feature in features:
    plt.figure(figsize=(8,4))
    sns.boxplot(
        x="Cluster",
        y=feature,
        data=df_cluster,
        palette="Set3"
    )
    plt.title(f"{feature} Distribution by Cluster")
    plt.show()
