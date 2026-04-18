import pandas as pd


pollution = pd.read_csv("delhi_pollution.csv")


weather = pd.read_csv("delhi_weather_clean.csv")


pollution['Date'] = pd.to_datetime(pollution['Date'])
weather['Date'] = pd.to_datetime(weather['Date'])


merged = pd.merge(pollution, weather, on='Date', how='inner')


merged.to_csv("delhi_raw.csv", index=False)

print("Pollution + Weather merged successfully!")
print("Total rows:", len(merged))
