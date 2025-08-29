import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 获取数据
stock_symbol = 'AAPL'
data = yf.Ticker(stock_symbol).history(period="1y")

# 增加一些特征
data['Prev_Close'] = data['Close'].shift(1)  # 前一天收盘价
data['MA5'] = data['Close'].rolling(window=5).mean()  # 5日均线
data['MA10'] = data['Close'].rolling(window=10).mean()  # 10日均线

# 删除缺失值
data.dropna(inplace=True)

# 特征和目标
X = data[['Open', 'High', 'Low', 'Volume', 'Prev_Close', 'MA5', 'MA10']]
y = data['Close']

# 切分数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练模型
model = LinearRegression()
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print(f'均方误差: {mse:.4f}')
