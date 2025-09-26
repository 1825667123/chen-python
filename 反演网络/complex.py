import torch
import torch.nn as nn
from torch.utils import data

# 生成数据
def synthetic_data(w, b, num_examples):
    
    X = torch.normal(0, 1, (num_examples, len(w)), dtype = torch.complex64)
    y = torch.matmul(X, w) + b
    y += torch.normal(0, 0.01, y.shape, dtype = torch.complex64)
    
    return X, y

def data_iter(batch_size, features, labels):
    dataset = data.TensorDataset(features, labels)
    data_iter = data.DataLoader(dataset, batch_size = batch_size, shuffle = True)
    return data_iter

if __name__ == "__main__":
    true_real = torch.tensor([2.0, 4.0])
    true_imag = torch.tensor([1.0, 3.0])
    true_w = torch.complex(true_real, true_imag)
    true_b = torch.complex(true_real[1:2], true_imag[1:2])

    num_samples = 100
    features, labels = synthetic_data(true_w, true_b, num_samples)

    # 定义模型
    net = nn.Linear(2, 1, dtype = torch.complex64)

    # 定义损失函数，nn.MSELoss()中好像没有实现复数方法QAQ
    def squared_loss(y_hat, y):
        return torch.square(abs(y_hat - y.reshape(y_hat.shape)))

    # 开始训练
    lr = 0.03
    num_epochs = 10
    batch_size = 10
    loss = squared_loss

    # 定义优化器
    optimer = torch.optim.SGD(net.parameters(), lr = lr)
    # lr = 0.003
    # momentum = 0.5
    # weight_decay = 0.01
    # optimer = torch.optim.SGD(net.parameters(), lr = lr, momentum = momentum, weight_decay = weight_decay)

    for epoch in range(num_epochs):
        for X, y in data_iter(batch_size, features, labels):
            l = loss(net(X), y)
            optimer.zero_grad()
            l.sum().backward()
            optimer.step()

        with torch.no_grad():
            train_l = loss(net(features), labels)
            print(f'epoch {epoch + 1}, loss {float(train_l.mean()):f}')

    for parameter in net.parameters():
        print(parameter)