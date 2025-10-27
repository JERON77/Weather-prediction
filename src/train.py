import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from data_prep import preprocess
import os

def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(64, input_shape=input_shape, return_sequences=False))
    model.add(Dense(1))  # predict temp only
    model.compile(optimizer='adam', loss='mse')
    return model

def main():
    window = 14
    # Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess(window=window)

    print("Training data shape:", X_train.shape, y_train.shape)
    print("Validation data shape:", X_test.shape, y_test.shape)

    # Build model
    model = build_model((X_train.shape[1], X_train.shape[2]))

    # Train model
    model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))

    # Evaluate
    loss = model.evaluate(X_test, y_test)
    print(f"Test loss: {loss}")

    # Save model
    os.makedirs('models', exist_ok=True)
    model.save('models/lstm_weather_model.keras')
    print("Model saved to models/lstm_weather_model.keras")

if __name__ == "__main__":
    main()
