# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Reshape, LSTM, Dense
from tensorflow.keras.models import Model

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt

# ----------------------
# 数据预处理函数
# ----------------------
def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()

    # 输入序列 (t-n, ... t-1)
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]

    # 输出序列 (t, t+1, ... t+n)
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]

    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg


# ----------------------
# 导入数据
# ----------------------
dataset = pd.read_csv("Panama dataset.csv", encoding='gbk')
values = dataset.values[:, 1:].astype('float32')  # 去掉第一列（日期），转 float32

# 超参数
n_in, n_out = 10, 6
n_vars = values.shape[1]

# 转换为监督学习格式
reframed = series_to_supervised(values, n_in, n_out)

# 选择需要的列（输入 + 目标变量）
contain_vars = []
for i in range(1, n_in+1):
    contain_vars += [('var%d(t-%d)' % (j, i)) for j in range(1, n_vars+1)]
data = reframed[contain_vars + ['var1(t)'] + [('var1(t+%d)' % j) for j in range(1, n_out)]]

values = data.values

# ----------------------
# 核心修改：70%训练、15%验证、15%测试 严格划分（时序数据按顺序拆分）
# ----------------------
total_size = values.shape[0]
# 训练集：0~70%
n_train = int(total_size * 0.7)
# 验证集：70%~85%（15%）
n_val = int(total_size * 0.85)
# 测试集：85%~100%（15%）

# 独立拆分三个互斥子集（时序数据必须按顺序，不能随机！）
train = values[:n_train, :]       # 训练集（70%）
val = values[n_train:n_val, :]    # 验证集（15%）
test = values[n_val:, :]          # 测试集（15%）

# 打印划分比例，验证是否正确
print(f"数据集总大小: {total_size}")
print(f"训练集大小: {len(train)} ({len(train)/total_size*100:.1f}%)")
print(f"验证集大小: {len(val)} ({len(val)/total_size*100:.1f}%)")
print(f"测试集大小: {len(test)} ({len(test)/total_size*100:.1f}%)")
print(f"总和验证: {(len(train)+len(val)+len(test))/total_size*100:.1f}%")

# ----------------------
# 数据归一化（严格方式：仅用训练集拟合scaler，避免数据泄露）
# ----------------------
scaler_all = StandardScaler()
# 训练集拟合+转换
train_scaled = scaler_all.fit_transform(train)
# 验证集/测试集仅转换（关键：不拟合，避免泄露）
val_scaled = scaler_all.transform(val)
test_scaled = scaler_all.transform(test)

# 单独对目标变量做缩放，保证反归一化正确
scaler_target = StandardScaler()
# 训练集目标变量拟合+转换
train_y_target = train[:, n_in*n_vars:]
train_y_target = scaler_target.fit_transform(train_y_target)
# 验证集/测试集目标变量仅转换
val_y_target = val[:, n_in*n_vars:]
val_y_target = scaler_target.transform(val_y_target)
test_y_target = test[:, n_in*n_vars:]
test_y_target = scaler_target.transform(test_y_target)

# ----------------------
# 构造 X, y（适配CNN-LSTM输入格式）
# ----------------------
# 训练集
train_X, train_y = train_scaled[:, :n_in*n_vars], train_y_target
train_X = train_X.reshape((train_X.shape[0], n_in, n_vars))
# 验证集
val_X, val_y = val_scaled[:, :n_in*n_vars], val_y_target
val_X = val_X.reshape((val_X.shape[0], n_in, n_vars))
# 测试集
test_X, test_y = test_scaled[:, :n_in*n_vars], test_y_target
test_X = test_X.reshape((test_X.shape[0], n_in, n_vars))

# ----------------------
# CNN-LSTM 模型（结构不变）
# ----------------------
def cnn_lstm_model():
    inputs = Input(shape=(train_X.shape[1], train_X.shape[2]))  #（时间步，特征数）
    conv1d = Conv1D(filters=64, kernel_size=3, activation='relu')(inputs)  # 提取局部特征
    maxpooling = MaxPooling1D(pool_size=2)(conv1d)  # 降维，保留关键特征
    reshaped = Reshape((-1, 64))(maxpooling)  # 调整维度以适配LSTM输入
    lstm = LSTM(128, activation='selu')(reshaped)   # 捕捉时序依赖
    outputs = Dense(train_y.shape[1])(lstm)     # 输出未来n_out个时间步的预测值
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss='mse', optimizer='adam')
    return model

# ----------------------
#
# ----------------------
model = cnn_lstm_model()
history = model.fit(
    train_X, train_y,
    epochs=50,
    batch_size=32,
    validation_data=(val_X, val_y),
    verbose=2
)

# ----------------------
# 预测 & 反归一化
# ----------------------
yhat = model.predict(test_X)

# 反归一化（目标变量专用 scaler）
inv_yhat = scaler_target.inverse_transform(yhat)
inv_y = scaler_target.inverse_transform(test_y)

# ----------------------
# 误差评估（保留原有逻辑）
# ----------------------
def mape(y_true, y_pred):
    mask = np.abs(y_true) > 1e-6  # 避免除以0
    return np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100

rmse = sqrt(mean_squared_error(inv_y, inv_yhat))
mae = mean_absolute_error(inv_y, inv_yhat)
r2 = r2_score(inv_y, inv_yhat)
mape_val = mape(inv_y, inv_yhat)

print("\n基础评估指标:")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)
print("MAPE:", mape_val)

# ---- 整体指标 ----
def overall_metrics(y_true, y_pred):
    # 展平成一维向量（把所有测试样本、所有预测步拼一起）
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return rmse, mae, r2, mape

rmse, mae, r2, mape = overall_metrics(inv_y, inv_yhat)
print("\n整体评估指标:")
print(f"Overall RMSE: {rmse:.4f}")
print(f"Overall MAE : {mae:.4f}")
print(f"Overall R²  : {r2:.4f}")
print(f"Overall MAPE: {mape:.4f}%")

# ----------------------
# 可视化预测结果（保留原有逻辑）
# ----------------------
plt.figure(figsize=(8,4))
plt.plot(inv_y[:,0], label="Real", linestyle="--")
plt.plot(inv_yhat[:,0], label="Predicted", linestyle="-")
plt.legend()
plt.show()