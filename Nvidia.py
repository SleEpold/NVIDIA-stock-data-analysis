import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
import joblib

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False 

df = pd.read_csv('MachineLearning/ending/NVIDIA_STOCK.csv')   # 读取数据集

# 二、数据清洗
df = df.dropna()  #删除缺失值
print(df.isnull().sum())    # 检查删除后的数据集是否还有缺失值
df.head()
df = df.drop(index=0)  #删除无效行
df.columns = ['Date', 'Adj Close', 'Close','High', 'Low', 'Open', 'Volume']    # 重命名列名
df.head() #检查列名
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')    #确保日期列格式正确
print(df['Date'].isnull().sum())  # 检查是否有日期转化为 NaT（即无效日期）
# df = df[df['Date'].notna()] # 删除日期为 NaT 的行
print(df.dtypes)    # 检查数据类型

columns_to_convert = ['Adj Close', 'Close', 'High', 'Low', 'Open', 'Volume']    # 将需要转换的列名列出

# 使用 pd.to_numeric 转换为数值类型，处理错误时填充为 NaN
for col in columns_to_convert:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Close'], label='收盘价', color='blue')
plt.title("NVIDIA 股票收盘价格趋势")
plt.xlabel("Date")
plt.ylabel("收盘价 (USD)")
plt.legend()
plt.show()

df['Daily Change'] = df['Close'].pct_change() # 计算每日涨跌幅 
df['Daily Change'].hist(bins=50, alpha=0.7, figsize=(10, 5))
plt.title("NVIDIA 每日收益率分布")
plt.show()

df['MA50'] = df['Close'].rolling(window=50).mean()
df['MA200'] = df['Close'].rolling(window=200).mean()
df[['Close', 'MA50', 'MA200']].plot(figsize=(12, 6), title="NVIDIA 价格移动平均线")
plt.show()

price_columns = ['Open', 'Close', 'High', 'Low']
df[price_columns].plot(kind='box', figsize=(10, 6))
plt.title("NVIDIA 股票价格箱线图")
plt.ylabel("价格 (USD)")
plt.grid()
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(df['Volume'], df['Close'], alpha=0.5, color='blue')
plt.title("成交量 vs 收盘价")
plt.xlabel("成交量")
plt.ylabel("收盘价 (USD)")
plt.grid()
plt.show()

df['Target'] = df['Close'].shift(-5)  # 创建预测目标列：未来5天的收盘价
df = df.dropna()# 删除缺失值

# 特征和目标
features = ['Close', 'MA50', 'MA200', 'Daily Change']
print(df.columns.tolist())
X = df[features]
y = df['Target']

# 数据分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 随机森林回归模型
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 预测
y_pred_rf = model.predict(X_test)

# 模型评估
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
print(f"Random Forest Mean Squared Error: {mse_rf}")
print(f"Random Forest R-squared: {r2_rf}")

# 保存随机森林模型
# joblib.dump(model, 'random_forest_model.pkl')
# print("随机森林模型已保存为 random_forest_model.pkl")

# 线性回归模型
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

# 预测
y_pred_linear = linear_model.predict(X_test)

# 模型评估
mse_linear = mean_squared_error(y_test, y_pred_linear)
r2_linear = r2_score(y_test, y_pred_linear)
print(f"Linear Regression Mean Squared Error: {mse_linear}")
print(f"Linear Regression R-squared: {r2_linear}")
    
# 保存线性回归模型
# joblib.dump(linear_model, 'linear_regression_model.pkl')
# print("线性回归模型已保存为 linear_regression_model.pkl")

# 决策树回归模型
dt_model = DecisionTreeRegressor(random_state=42)  # 创建决策树模型
dt_model.fit(X_train, y_train)  # 训练模型
    
# 预测
y_pred_dt = dt_model.predict(X_test)
    
# 模型评估
mse_dt = mean_squared_error(y_test, y_pred_dt)
r2_dt = r2_score(y_test, y_pred_dt)
print(f"Decision Tree Mean Squared Error: {mse_dt}")
print(f"Decision Tree R-squared: {r2_dt}")

# 保存决策树模型
# joblib.dump(dt_model, 'decision_tree_model.pkl')
# print("决策树模型已保存为 decision_tree_model.pkl")



from sklearn.metrics import mean_absolute_error

# 计算MAE和RMSE
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)

mae_linear = mean_absolute_error(y_test, y_pred_linear)
rmse_linear = np.sqrt(mse_linear)

mae_dt = mean_absolute_error(y_test, y_pred_dt)
rmse_dt = np.sqrt(mse_dt)

print(f"随机森林模型 - MAE: {mae_rf:.4f}, RMSE: {rmse_rf:.4f}")
print(f"线性回归模型 - MAE: {mae_linear:.4f}, RMSE: {rmse_linear:.4f}")
print(f"决策树模型 - MAE: {mae_dt:.4f}, RMSE: {rmse_dt:.4f}")


# 绘制随机森林模型的对比图
plt.figure(figsize=(10, 6))
plt.plot(y_test.values, label="实际价格", color='blue')
plt.plot(y_pred_rf, label="随机森林预测价格", color='red')
plt.title("随机森林模型：对比实际价格和预测价格")
plt.xlabel("样本")
plt.ylabel("股价 (USD)")
plt.legend()
plt.show()

# 绘制线性回归模型的对比图
plt.figure(figsize=(10, 6))
plt.plot(y_test.values, label="实际价格", color='blue')
plt.plot(y_pred_linear, label="线性回归预测价格", color='green')
plt.title("线性回归模型：对比实际价格和预测价格")
plt.xlabel("样本")
plt.ylabel("股价 (USD)")
plt.legend()
plt.show()
    
# 绘制决策树模型的对比图
plt.figure(figsize=(10, 6))
plt.plot(y_test.values, label="实际价格", color='blue')
plt.plot(y_pred_dt, label="决策树预测价格", color='purple')
plt.title("决策树模型：对比实际价格和预测价格")
plt.xlabel("样本")
plt.ylabel("股价 (USD)")
plt.legend()
plt.show()