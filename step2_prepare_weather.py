import pandas as pd


weather = pd.read_csv("delhi_weather.csv")


weather.columns = weather.columns.str.strip()


weather['datetime_utc'] = pd.to_datetime(weather['datetime_utc'])


weather['Date'] = weather['datetime_utc'].dt.date


weather = weather[['Date', '_tempm', '_hum', '_wspdm']]


weather.rename(columns={
    '_tempm': 'Temperature',
    '_hum': 'Humidity',
    '_wspdm': 'WindSpeed'
}, inplace=True)


weather_daily = weather.groupby('Date').mean().reset_index()


weather_daily.to_csv("delhi_weather_clean.csv", index=False)

print("Weather prepared successfully!")
