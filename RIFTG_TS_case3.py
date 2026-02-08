import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error,mean_absolute_error
import matplotlib.pyplot as plt
from math import *
import random
import time

from RIFTG_model import FTGNN
# from static_adj import adj_matrix
from HMSE import Euc_distance
from adj_macro import adj_matrix

#新数据片段拆分
train_num=6000
valid_num=1000
test_num=1000

d_feature = 27
input_length=40
threshold = 0.8
alpha=0.1
learning_rate=0.002
batch_size = 10
num_epoch=10

fault_three = torch.tensor([5, 19, 22])

#数据条数拆分
num_trainvalid=(train_num+valid_num)
num_test=test_num
total_num=num_trainvalid+num_test

data_initial = pd.read_csv(r"D:\pycharm.data\博一\软测量研究\钢铁性能研究\all_data.csv")
data_initial = data_initial.iloc[:11000, :]
data=np.asarray(data_initial)

# 数据转化:
x_temp = data[:, :-3]
y_temp = data[:, -2]

data_x =x_temp[:train_num + valid_num + test_num + input_length]
data_y =y_temp[:train_num + valid_num + test_num + input_length].reshape(-1,1)

scaler_X = MinMaxScaler()
scaler_Y=MinMaxScaler()

X_data=scaler_X.fit_transform(data_x)
Y_data=scaler_Y.fit_transform(data_y)

random_value=0.8
fault_three = torch.tensor([5, 19, 22])
random_array = np.random.uniform(low=1, high=2.5, size=(X_data.shape[0], ))
a=X_data[:,fault_three[0]]
X_data[:,fault_three[0]]=X_data[:,fault_three[0]]*np.log(random_array)
X_data[:,fault_three[1]]=X_data[:,fault_three[1]]*np.log(random_array)
X_data[:,fault_three[2]]=X_data[:,fault_three[2]]*np.log(random_array)

#提取训练片段
feature_train=[]
label_train=[]
for i in range(0, train_num):
    feature_train.append(X_data[i:i + input_length, :])
    label_train.append(Y_data[i + input_length-1])

#训练集
train_x=np.asarray(feature_train)
train_y=np.asarray(label_train)

#提取验证片段
feature_valid=[]
label_valid=[]
for i in range(train_num, train_num+valid_num):
    feature_valid.append(X_data[i:i + input_length, :])
    label_valid.append(Y_data[i + input_length-1])

#验证集
valid_x=np.asarray(feature_valid)
valid_y=np.asarray(label_valid)

#提取测试片段
feature_test=[]
label_test=[]

for i in range(train_num+valid_num-input_length+1, train_num+valid_num+test_num-input_length+1 ):
    feature_test.append(X_data[i:i + input_length, :])
    label_test.append(Y_data[i + input_length-1])

#测试集
test_x=np.asarray(feature_test)
test_y=np.asarray(label_test)

# 计算数据邻接矩阵
X_data_train =X_data[:train_num + input_length]
X_data_valid =X_data[train_num + input_length:train_num + valid_num + input_length]
X_data_test =X_data[train_num + valid_num + input_length:train_num + valid_num + test_num + input_length]

adj_train_1=torch.from_numpy(adj_matrix(np.expand_dims(X_data_train,axis=0), np.expand_dims(X_data_train,axis=0))).float()
adj_valid_1=torch.from_numpy(adj_matrix(np.expand_dims(X_data_valid,axis=0), np.expand_dims(X_data_valid,axis=0))).float()
adj_test_1=torch.from_numpy(adj_matrix(np.expand_dims(X_data_test,axis=0), np.expand_dims(X_data_test,axis=0))).float()

# 数据集的构造
class MyDataset(Dataset):
    def __init__(self,x_tensor,y_tensor):
        self.feature=x_tensor
        self.label=y_tensor

    def __getitem__(self, index):
        return self.feature[index],self.label[index]

    def __len__(self):
        return self.feature.size(0)

#训练集
train_dataset=MyDataset(torch.from_numpy(train_x).float(),torch.from_numpy(train_y).float())
train_loader=DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

#验证集
valid_dataset=MyDataset(torch.from_numpy(valid_x).float(),torch.from_numpy(valid_y).float())
valid_loader=DataLoader(dataset=valid_dataset, batch_size=batch_size, shuffle=True)

#测试集
test_dataset=MyDataset(torch.from_numpy(test_x).float(),torch.from_numpy(test_y).float())
test_loader=DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

model=FTGNN(d_feature,input_length)

optimizer=torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_func=nn.MSELoss()

#开始训练周期循坏
plot_losses=[]
for epoch in range(1,num_epoch+1):
    # 将解码器置于训练状态，并让dropout工作
    time_start1 = time.time()
    train_loss = []

    # 对训练数据进行循环
    for step, data_batch in enumerate(train_loader):
        x_train_temp = data_batch[0].permute(0,2,1)
        fault_num = fault_three
        node_num = torch.arange(0, x_train_temp.size()[1])
        mask = ~torch.isin(node_num, fault_num)
        normal_num = node_num[mask]
        S = Euc_distance(x_train_temp, x_train_temp, normal_num)
        S = torch.from_numpy(S).float()
        adj = adj_train_1
        output = model(x_train_temp, adj, S, fault_num, alpha, threshold)
        y_train = data_batch[1]
        loss=loss_func(output,y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss.append(loss.data.numpy())

    time_end1 = time.time()
    interval_train = time_end1 - time_start1

    #模型验证
    time_start2 = time.time()
    valid_loss = []
    for step, (x, y) in enumerate(valid_loader):
        x_valid_temp = x.permute(0,2,1)
        fault_num = fault_three
        node_num = torch.arange(0, x_valid_temp.size()[1])
        mask = ~torch.isin(node_num, fault_num)
        normal_num = node_num[mask]
        S = Euc_distance(x_valid_temp, x_valid_temp, normal_num)
        S = torch.from_numpy(S).float()
        adj = adj_valid_1
        output = model(x_valid_temp, adj, S, fault_num, alpha, threshold)
        y_valid = y
        loss = loss_func(output, y_valid)
        valid_loss.append(loss.data.numpy())
    time_end2 = time.time()
    interval_valid = time_end2 - time_start2
    print("第%d个Epoch,训练损失：%.4f,校验损失：%.4f，训练时间：%.4f，验证时间：%.4f" % (
        epoch, np.mean(train_loss), np.mean(valid_loss), interval_train, interval_valid))

#模型测试
y_predict_all =torch.tensor([])
y_actual=torch.tensor([])
test_loss=[]
for step,(x, y) in enumerate(test_loader):
    x_test_temp = x.permute(0, 2, 1)
    fault_num = fault_three
    node_num = torch.arange(0, x_test_temp.size()[1])
    mask = ~torch.isin(node_num, fault_num)
    normal_num = node_num[mask]
    S = Euc_distance(x_test_temp, x_test_temp, normal_num)
    S = torch.from_numpy(S).float()
    adj = adj_test_1
    output = model(x_test_temp, adj, S, fault_num, alpha, threshold)
    y_predict_all=torch.cat((y_predict_all,output),0)
    y_actual = torch.cat((y_actual, y.unsqueeze(1)), 0)
    loss = loss_func(output, y)
    test_loss.append(loss.data.numpy())
print("测试损失：%.4f" % (np.mean(test_loss)))

rel_y=y_actual.data.numpy()
pre_y=y_predict_all.data.numpy().reshape(-1,1)

rel_y=scaler_Y.inverse_transform(rel_y.reshape(-1,1)).squeeze(1)
pre_y=scaler_Y.inverse_transform(pre_y.reshape(-1,1)).squeeze(1)

actual_target= rel_y
predict_target= pre_y

target=pd.DataFrame(columns=["predicted value", "actual value", "R_score", "RMSE", "MAE",  "Error"])
target["predicted value"] = predict_target
target["actual value"] = actual_target

R_score=r2_score(actual_target, predict_target)
RMSE = sqrt(mean_squared_error(actual_target, predict_target))
MAE = mean_absolute_error(actual_target, predict_target)
Error = actual_target - predict_target

target["R_score"] = R_score
target["RMSE"] = RMSE
target["MAE"] = MAE
target["Error"] = Error

target.to_csv(r"F:\博四plus\容错软测量论文\论文结果\钢铁性能\FTGNN模型\case3"
           r"\FTGNN模型预测TS的"+"R平方为"+str(round(R_score,4))+"真实值与预测值对比.csv")

print("FTGNN模型TS当前步预测的R_score: %f" % R_score)
print("FTGNN模型TS当前步预测的RMSE: %f" % RMSE)
print("FTGNN模型TS当前步预测的MAE: %f" % MAE)
