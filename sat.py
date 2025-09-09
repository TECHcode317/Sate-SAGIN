import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import networkx as nx


from google.colab import files
uploaded = files.upload()

df = pd.read_csv("starlink_csv.csv").dropna()


features = ['Latitude', 'Longitude', 'Altitude_km', 'Inclination_deg', 'Eccentricity', 'Mean_Motion_orbits_per_day']
scaler = MinMaxScaler()
df[features] = scaler.fit_transform(df[features])


coords = df[['Latitude', 'Longitude', 'Altitude_km']].values
knn = NearestNeighbors(n_neighbors=5)
edges = knn.fit(coords).kneighbors_graph(coords, mode='connectivity').tocoo()

x = torch.tensor(df[features].values, dtype=torch.float)
edge_index = torch.tensor(np.vstack((edges.row, edges.col)), dtype=torch.long)
data = Data(x=x, edge_index=edge_index)


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)

model = GCN(in_channels=6, hidden_channels=16, out_channels=2)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
data = data.to(device)


labels = (df['Mean_Motion_orbits_per_day'] > 0.07).astype(int).values
data.y = torch.tensor(labels, dtype=torch.long)

num_nodes = data.num_nodes
perm = torch.randperm(num_nodes)
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
test_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[perm[:int(0.8 * num_nodes)]] = True
test_mask[perm[int(0.8 * num_nodes):]] = True
data.train_mask = train_mask
data.test_mask = test_mask


optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
losses, accs = [], []

for epoch in range(50):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    model.eval()
    pred = out.argmax(dim=1)
    acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    losses.append(loss.item())
    accs.append(acc)
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, Accuracy: {acc:.4f}")


plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(losses); plt.title("Training Loss")
plt.subplot(1, 2, 2)
plt.plot(accs); plt.title("Test Accuracy")
plt.show()

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(df['Latitude'], df['Longitude'], df['Altitude_km'], c=df['Altitude_km'], cmap='viridis', s=5)
plt.colorbar(sc, label="Altitude (km)")
ax.set_xlabel('Latitude')
ax.set_ylabel('Longitude')
ax.set_zlabel('Altitude (km)')
ax.set_title("🛰️ Starlink Satellite Positions (3D View)")
plt.show()


G = nx.Graph()
positions = {i: (df['Latitude'].iloc[i], df['Longitude'].iloc[i]) for i in range(len(df))}
for i, j in zip(edges.row, edges.col):
    G.add_edge(i, j)

plt.figure(figsize=(10, 8))
nx.draw(G, pos=positions, node_size=5, edge_color='gray', node_color='blue', alpha=0.6)
plt.title("📡 Satellite Communication Graph (Lat-Lon)")
plt.xlabel("Latitude")
plt.ylabel("Longitude")
plt.show()


model.eval()
with torch.no_grad():
    embeddings = model(data).cpu().numpy()

pca = PCA(n_components=2)
projected = pca.fit_transform(embeddings)

plt.figure(figsize=(8, 6))
plt.scatter(projected[:, 0], projected[:, 1], c=labels, cmap='coolwarm', s=5)
plt.title("🧠 GCN Embedding Visualization (PCA Projection)")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.colorbar(label="Task Class")
plt.grid(True)
plt.show()
