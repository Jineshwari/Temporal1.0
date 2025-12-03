import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import os

# ==== Load Dataset ====
df = pd.read_csv("./data.tsv", sep="\t")

# Convert timestamp
df['created_utc'] = pd.to_datetime(df['created_utc'], unit='s')

# Filter hoax posts using label column
# For your dataset, 1 = hoax (change if needed)
hoax_df = df[df['2_way_label'] == 1]

# Group by day (you can change to 'H' for hour)
grouped = hoax_df.resample('D', on='created_utc').size().reset_index(name='hoax_count')

# ==== Plot Trend ====
plt.figure(figsize=(12, 5))
plt.plot(grouped['created_utc'], grouped['hoax_count'], marker='o')
plt.title("Hoax Activity Over Time")
plt.xlabel("Time")
plt.ylabel("Hoax Count")
plt.grid(True)
plt.tight_layout()
os.makedirs("./output_final", exist_ok=True)
plt.savefig("./output_final/temporal_trends.png")
plt.close()

print("✓ Trend graph saved → output_final/temporal_trends.png")

# ==== Prepare prophet dataframe ====
ts = grouped.rename(columns={'created_utc': 'ds', 'hoax_count': 'y'})

if len(ts) < 2:
    print("❗ Not enough time-series data to run forecasting. Only trend graph created.")
    exit()

# ==== Prophet Forecast ====
model = Prophet()
model.fit(ts)

# Infer frequency automatically
freq = pd.infer_freq(ts['ds'])
print("Detected frequency:", freq)

if freq is None:
    freq = 'D'
    periods = 30
elif 'H' in freq:
    periods = 72
elif 'D' in freq:
    periods = 30
elif 'W' in freq:
    periods = 12
elif 'M' in freq:
    periods = 12
else:
    periods = 30

future = model.make_future_dataframe(periods=periods, freq=freq)
forecast = model.predict(future)

# ==== Save Forecast Graph ====
fig = model.plot(forecast)
plt.title("Predicted Hoax Activity (Prophet Forecast)")
plt.xlabel("Time")
plt.ylabel("Predicted Hoax Count")
plt.tight_layout()
plt.savefig("./output_final/temporal_forecast.png")
plt.close()

print("✓ Forecast graph saved → output_final/temporal_forecast.png")
print("\n🎉 Temporal analysis completed successfully 🎉")
