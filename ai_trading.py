# ai_trading.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

class StockPredictor:
    def __init__(self, data):
        self.data = data
        self.model = RandomForestRegressor()

    def preprocess_data(self):
        # Basic preprocessing
        self.data['Return'] = self.data['Close'].pct_change()
        self.data.dropna(inplace=True)
        X = self.data[['Open', 'High', 'Low', 'Volume']]
        y = self.data['Return']
        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train(self):
        X_train, X_test, y_train, y_test = self.preprocess_data()
        self.model.fit(X_train, y_train)
        return self.model.score(X_test, y_test)

    def predict(self, new_data):
        return self.model.predict(new_data)

# Example usage:
# df = pd.read_csv('stock_data.csv')
# predictor = StockPredictor(df)
# accuracy = predictor.train()
# print(f'Model accuracy: {accuracy}')
