import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


data = pd.read_csv("delhi_raw.csv")

print("Total rows:", len(data))


data = data.dropna()

print("Rows after cleaning:", len(data))


features = ['PM2.5', 'PM10', 'Temperature', 'Humidity', 'WindSpeed']

X = data[features]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

data['Cluster'] = clusters

data.to_csv("delhi_clustered.csv", index=False)



score = silhouette_score(X_scaled, clusters)
print("Silhouette Score:", score)


plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters)
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Environmental DNA Clusters")
plt.show()


print("\nCluster Summary:")
print(data.groupby('Cluster')[features].mean())
print("\nCluster Size:")
print(data['Cluster'].value_counts())
