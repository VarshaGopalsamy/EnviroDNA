import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("delhi_clustered.csv")



data['Date'] = pd.to_datetime(data['Date'])
data['Month'] = data['Date'].dt.month

season_cluster = data.groupby(['Month', 'Cluster']).size().unstack()

season_cluster.plot()
plt.title("Seasonal Distribution of Environmental Patterns")
plt.ylabel("Number of Days")
plt.show()
