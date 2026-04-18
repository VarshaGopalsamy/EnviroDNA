import pandas as pd

data = pd.read_csv("india_air_quality.csv")
data['Datetime'] = pd.to_datetime(data['Datetime'])


delhi = data[data['City'] == "Delhi"]


delhi.to_csv("delhi_pollution.csv", index=False)

print("Delhi pollution data saved successfully!")
