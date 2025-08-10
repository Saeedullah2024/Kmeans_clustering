import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
df = pd.read_csv('Mall_Customers.csv')
#print(df.isnull().sum())
df = df.dropna()
#print(df.isnull().sum())

sns.scatterplot(x = df['Age'] , y=df['Spending_Score'])
plt.show()

X = df[['Spending_Score' , 'Annual_Income']]
scalar = StandardScaler()
XScaled = scalar.fit_transform(X)
print(XScaled)

sns.scatterplot(x=XScaled[:,0] , y=XScaled[:,1])
plt.show()

#Elbow Method
WCSS = []
for k in range(1 , 11):
    Model = KMeans(n_clusters=k , init='k-means++')
    Model.fit(XScaled)
    WCSS.append(Model.inertia_)

silhoutee = []
for k in range(2 , 11):
    Model = KMeans(n_clusters=k , init='k-means++')
    Model.fit(XScaled)
    score = silhouette_score(XScaled , Model.labels_)
    silhoutee.append(score)

plt.plot(range(1 , 11) , WCSS , marker='o' , linestyle='-' , c='red')
plt.plot(range(1 , 11) , WCSS , linestyle='--' , c='green')
plt.grid(True)
plt.show()

bestscore = silhoutee.index(max(silhoutee)) + 2

best_model = KMeans(n_clusters=5 , init='k-means++' , random_state=42)
best_model.fit(XScaled)
Labels = best_model.labels_
centroids = best_model.cluster_centers_

plt.figure(figsize=(10, 7))

# Scatter plot of points with color by cluster
plt.scatter(XScaled[:, 0], XScaled[:, 1], c=Labels, cmap='viridis', alpha=0.7)

# Plot centroids
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='red', marker='o', label='Centroids')
plt.title("KMeans Clustering with 5 Clusters")
plt.xlabel("Feature 1 (Standardized)")
plt.ylabel("Feature 2 (Standardized)")
plt.legend()
plt.grid(True)
plt.show()
