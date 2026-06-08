# ====================================
# CUSTOMER CLUSTERING - K MEANS (UAS)
# ====================================

# Import Library
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.model_selection import train_test_split


# ====================================
# LOAD DATASET
# ====================================
df = pd.read_csv("online_retail_real_world.csv")


# ====================================
# PREPROCESSING
# ====================================

# Hapus missing value penting
df = df.dropna(subset=['CustomerID', 'UnitPrice'])

# Menjadikan data customer
customer_data = df.groupby('CustomerID').agg({
    'UnitPrice': 'sum',
    'OrderID': 'count'
}).reset_index()

# Rename kolom
customer_data.columns = [
    'CustomerID',
    'TotalBelanja',
    'JumlahTransaksi'
]

print("===== DATA CUSTOMER =====")
print(customer_data.head())


# ====================================
# PILIH FITUR
# ====================================
X = customer_data[
    ['TotalBelanja', 'JumlahTransaksi']
]


# ====================================
# SCALING
# ====================================
scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)


# ====================================
# DATA SPLITTING 80:20
# ====================================
X_train, X_test = train_test_split(
    X_scaled,
    test_size=0.2,
    random_state=42
)

print("\n===== DATA SPLITTING =====")
print("Jumlah Training :", len(X_train))
print("Jumlah Testing  :", len(X_test))


# ====================================
# ELBOW METHOD
# ====================================
wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_train)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(
    range(1,11),
    wcss,
    marker='o'
)

plt.title('Elbow Method')
plt.xlabel('Jumlah Cluster')
plt.ylabel('WCSS')
plt.grid(True)

plt.show()


# ====================================
# HYPERPARAMETER TUNING
# ====================================

print("\n===== HYPERPARAMETER TUNING =====")

hasil_tuning = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_train)

    score = silhouette_score(
        X_train,
        labels
    )

    hasil_tuning.append([k, score])

hasil_df = pd.DataFrame(
    hasil_tuning,
    columns=[
        'K',
        'Silhouette Score'
    ]
)

print("\nHasil Tuning:")
print(hasil_df)

# Cari K terbaik
best_k = hasil_df.loc[
    hasil_df['Silhouette Score'].idxmax(),
    'K'
]

best_score = hasil_df[
    'Silhouette Score'
].max()

print("\nK Terbaik :", best_k)
print(
    "Silhouette Score Terbaik :",
    round(best_score,4)
)

# Grafik tuning
plt.figure(figsize=(8,5))

plt.plot(
    hasil_df['K'],
    hasil_df['Silhouette Score'],
    marker='o'
)

plt.title(
    'Hyperparameter Tuning K-Means'
)

plt.xlabel(
    'Jumlah Cluster (K)'
)

plt.ylabel(
    'Silhouette Score'
)

plt.grid(True)

plt.show()


# ====================================
# TRAINING MODEL FINAL
# ====================================

kmeans = KMeans(
    n_clusters=int(best_k),
    random_state=42,
    n_init=10
)

kmeans.fit(X_train)

labels = kmeans.predict(X_train)


# ====================================
# VISUALISASI CLUSTER
# ====================================

plt.figure(figsize=(10,6))

for cluster in range(int(best_k)):

    plt.scatter(
        X_train[labels == cluster, 0],
        X_train[labels == cluster, 1],
        label=f'Cluster {cluster}'
    )

# Centroid
centroids = kmeans.cluster_centers_

plt.scatter(
    centroids[:,0],
    centroids[:,1],
    s=300,
    marker='X',
    label='Centroid'
)

plt.xlabel('Total Belanja')
plt.ylabel('Jumlah Transaksi')

plt.title(
    f'Customer Clustering (K={best_k})'
)

plt.legend()

plt.show()


# ====================================
# EVALUASI MODEL
# ====================================

sil_score = silhouette_score(
    X_train,
    labels
)

dbi = davies_bouldin_score(
    X_train,
    labels
)

ch_score = calinski_harabasz_score(
    X_train,
    labels
)

print("\n===== HASIL EVALUASI =====")

print(
    "Silhouette Score      :",
    round(sil_score,4)
)

print(
    "Davies-Bouldin Index  :",
    round(dbi,4)
)

print(
    "Calinski-Harabasz Score :",
    round(ch_score,4)
)


# ====================================
# INTERPRETASI CLUSTER
# ====================================

print("\n===== RATA-RATA TIAP CLUSTER =====")

customer_train = pd.DataFrame(
    X_train,
    columns=[
        'TotalBelanja',
        'JumlahTransaksi'
    ]
)

customer_train['Cluster'] = labels

print(
    customer_train.groupby(
        'Cluster'
    ).mean()
)