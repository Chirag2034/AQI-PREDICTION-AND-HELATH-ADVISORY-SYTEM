import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------------
# Load Data
# -------------------------------
df = pd.read_csv('delhi-weather-aqi-2025.csv')

# Handle missing values
df = df.fillna(method='ffill')

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# -------------------------------
# Auto-detect AQI column
# -------------------------------
possible_cols = ['aqi', 'pm2.5', 'pm25', 'pm_2_5', 'pm10']

target_col = None
for col in df.columns:
    if col in possible_cols:
        target_col = col
        break

if target_col is None:
    st.error(f"No AQI-related column found.\nAvailable columns: {list(df.columns)}")
    st.stop()

st.write(f"Using column: **{target_col}**")

data = df[[target_col]].values

# -------------------------------
# Normalize
# -------------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# -------------------------------
# Create dataset
# -------------------------------
def create_dataset(data, time_step=10):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:i+time_step])
        y.append(data[i+time_step])
    return np.array(X), np.array(y)

X, y = create_dataset(data_scaled, 10)

# -------------------------------
# Train-Test Split
# -------------------------------
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -------------------------------
# Build Model
# -------------------------------
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(10,1)))
model.add(Dropout(0.2))
model.add(LSTM(32))
model.add(Dropout(0.2))
model.add(Dense(1))

optimizer = Adam(learning_rate=0.001)

model.compile(optimizer=optimizer, loss='mse')

# -------------------------------
# Callbacks (Early Stopping)
# -------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# -------------------------------
# Train Model
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=0
)

# -------------------------------
# Plot Loss Graph
# -------------------------------
st.subheader("📉 Training vs Validation Loss")

fig = plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
st.pyplot(fig)

# -------------------------------
# Evaluate Model
# -------------------------------
test_loss = model.evaluate(X_test, y_test, verbose=0)
st.write(f"📊 Test Loss (MSE): {test_loss:.4f}")

# -------------------------------
# Health Advisory
# -------------------------------
def health_advisory(aqi):
    if aqi <= 50:
        return "Good 😊 Air quality is satisfactory."
    elif aqi <= 100:
        return "Moderate 😐 Sensitive people should take care."
    elif aqi <= 200:
        return "Unhealthy 😷 Avoid outdoor activities."
    elif aqi <= 300:
        return "Very Unhealthy ⚠️ Wear mask, stay indoors."
    else:
        return "Hazardous ☠️ Health warning!"

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌍 AQI Prediction Chatbot")

st.write("Enter last 10 AQI values (comma-separated):")

user_input = st.text_input("Example: 120,130,125,140,150,160,155,145,135,140")

if st.button("Predict AQI"):
    try:
        values = list(map(float, user_input.split(',')))

        if len(values) != 10:
            st.error("❌ Please enter exactly 10 values")
        else:
            arr = np.array(values).reshape(-1,1)
            arr_scaled = scaler.transform(arr)
            arr_scaled = arr_scaled.reshape(1,10,1)

            pred = model.predict(arr_scaled)
            pred = scaler.inverse_transform(pred)[0][0]

            st.success(f"📊 Predicted AQI: {pred:.2f}")
            st.info(health_advisory(pred))

    except:
        st.error("❌ Invalid input format")
