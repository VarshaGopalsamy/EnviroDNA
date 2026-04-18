import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.utils import resample
import joblib


data = pd.read_csv("delhi_clustered.csv")


data['Pollution_Level'] = pd.cut(
    data['PM2.5'],
    bins=[0, 100, 200, 500],
    labels=['Low', 'Moderate', 'High']
)


data['Date'] = pd.to_datetime(data['Date'])
data['Month'] = data['Date'].dt.month


print("Original Class Distribution:")
print(data['Pollution_Level'].value_counts())


df_high = data[data['Pollution_Level'] == 'High']
df_mod = data[data['Pollution_Level'] == 'Moderate']
df_low = data[data['Pollution_Level'] == 'Low']

max_samples = max(len(df_high), len(df_mod), len(df_low))

df_high_bal = resample(df_high, replace=True, n_samples=max_samples, random_state=42)
df_mod_bal = resample(df_mod, replace=True, n_samples=max_samples, random_state=42)
df_low_bal = resample(df_low, replace=True, n_samples=max_samples, random_state=42)

balanced_data = pd.concat([df_high_bal, df_mod_bal, df_low_bal])

print("\nBalanced Class Distribution:")
print(balanced_data['Pollution_Level'].value_counts())


features = ['Temperature', 'Humidity', 'WindSpeed', 'Month']
X = balanced_data[features]
y = balanced_data['Pollution_Level']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize features for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


joblib.dump(model, "pollution_model.pkl")

print("\nModel trained and saved successfully!")
