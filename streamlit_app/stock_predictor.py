import streamlit as st
from datetime import date
import yfinance as yf
import math
from plotly import graph_objs as go
import numpy as np
from tensorflow.keras.layers import Dropout, LSTM, Dense
from tensorflow.keras.models import Sequential
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error as mse
import base64

# ---------- Set Background Image with Overlay ----------
def set_bg_image():
    with open("backgroung.jpg", "rb") as f:
        data = f.read()
        encoded = base64.b64encode(data).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(rgba(0,0,0,0.55), rgba(0,0,0,0.55)), url("data:image/jpg;base64,{encoded}");
            background-attachment: fixed;
            background-size: cover;
            background-repeat: no-repeat;
            background-position: center;
            color: white;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------- Landing Section ----------
def landing_section():
    set_bg_image()
    st.image("logo.png", width=120)
    st.markdown("<h1 style='text-align: center; color: #4CAF50;'>Welcome to Previzia</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center;'>See the Market Before It Moves</h3>", unsafe_allow_html=True)
    st.write("---")

    st.markdown("""
    <div style='text-align: center; font-size: 18px;'>
        📊 Predict future stock prices using AI-powered LSTM models.<br>
        🇮🇳 Focused on Indian markets with support for global giants.<br>
        <br><br>
        <b>Scroll down or select a stock below to get started!</b>
    </div>
    """, unsafe_allow_html=True)
    st.write("")

# ---------- Main App ----------
def main_app():
    landing_section()

    START = "2015-01-01"
    TODAY = date.today().strftime("%Y-%m-%d")

    stocks = {
        "Reliance": "RELIANCE.NS",
        "Tata Consultancy": "TCS.NS",
        "Infosys": "INFY.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
        "Apple": "AAPL",
        "Microsoft": "MSFT"
    }

    selectedStockName = st.selectbox("Select stock for prediction", list(stocks.keys()))
    selectedStock = stocks[selectedStockName]

    years = st.slider("Years of prediction:", 1, 4)
    period = years * 365

    @st.cache_data
    def loadData(ticker):
        try:
            data = yf.download(ticker, START, TODAY)
            if data is not None and not data.empty:
                data.reset_index(inplace=True)
                return data
            else:
                return pd.DataFrame()
        except Exception as e:
            st.error(f"⚠️ Error fetching data for {ticker}: {e}")
            return pd.DataFrame()

    def plotPredictionData(data1):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data1['Date'], y=data1['Close'], name='Predicted Price'))
        fig.layout.update(title_text="Prediction Data", xaxis_rangeslider_visible=True)
        st.plotly_chart(fig)

    with st.spinner('📥 Loading stock data...'):
        data = loadData(selectedStock)

    if data.empty:
        st.error("❌ Failed to load stock data. Please try a different stock or check your internet connection.")
        st.stop()

    st.subheader("Raw Data")
    st.write(data.tail())

    # Preprocessing
    with st.spinner("⚙️ Preprocessing and training model..."):
        try:
            train_dates = pd.to_datetime(data['Date'])
            cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            df_for_training = data[cols].astype(float)

            if df_for_training.empty or df_for_training.shape[0] < 15:
                st.error("❌ Not enough data to train model. Try selecting another stock or reduce prediction years.")
                st.stop()

            scaler = StandardScaler()
            df_scaled = scaler.fit_transform(df_for_training)

            trainX, trainY = [], []
            n_future, n_past = 1, 14

            for i in range(n_past, len(df_scaled) - n_future + 1):
                trainX.append(df_scaled[i - n_past:i, :])
                trainY.append(df_scaled[i + n_future - 1:i + n_future, 3])  # 'Close' is index 3

            trainX, trainY = np.array(trainX), np.array(trainY)

            if len(trainX) == 0:
                st.error("❌ Not enough data after scaling. Please try another stock or shorten the prediction period.")
                st.stop()

            model = Sequential([
                LSTM(64, activation='relu', input_shape=(trainX.shape[1], trainX.shape[2]), return_sequences=True),
                LSTM(64, activation='relu', return_sequences=True),
                LSTM(32, activation='relu', return_sequences=False),
                Dropout(0.2),
                Dense(1)
            ])

            model.compile(optimizer='adam', loss='mse')
            model.fit(trainX, trainY, epochs=10, batch_size=16, validation_split=0.1, verbose=0)

        except Exception as e:
            st.error(f"⚠️ Error during model training: {str(e)}")
            st.stop()

    with st.spinner("📈 Making predictions..."):
        try:
            forecast_period_dates = pd.date_range(list(train_dates)[-1], periods=period, freq='1d').tolist()
            forecast = model.predict(trainX[-period:])
            forecast_copies = np.repeat(forecast, df_for_training.shape[1], axis=-1)
            y_pred_future = scaler.inverse_transform(forecast_copies)[:, 3]  # 'Close'

            forecast_dates = [time_i.date() for time_i in forecast_period_dates]
            df_forecast = pd.DataFrame({'Date': np.array(forecast_dates), 'Close': y_pred_future})
            df_forecast['Date'] = pd.to_datetime(df_forecast['Date'])

            plotPredictionData(df_forecast)

            # RMSE
            actual = data['Close'][:len(df_forecast)]
            predicted = df_forecast['Close'][:len(actual)]
            rmse = math.sqrt(mse(actual, predicted))
            st.success(f"📉 Root Mean Squared Error (RMSE) for {selectedStockName}: {rmse:.2f}")
        except Exception as e:
            st.error(f"⚠️ Prediction failed: {str(e)}")

# ---------- Run App ----------
main_app()
