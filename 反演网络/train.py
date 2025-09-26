import torch
import torch.nn as nn
from inverse import Inverse
from load_data import load_data

def init_weights(m):
    if type(m) == nn.Linear:
        # nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.weight)

def l2Loss(y_hat, y):
    error = abs(y_hat - y)
    return torch.square(error).sum()

def train(train_num, lr, momentum, weight_decay, epochs, device = "cpu", mx = 96, mz = 96, nt = 48, nr = 48):

    Etot, Esct = load_data(device = device)
    net = Inverse((mx, mz), (nt, nr), device = device)
    net.to(device)
    # 权重初始化
    net.apply(init_weights)

    # 定义学习率, 冲量以及权重衰减

    # optimizer = torch.optim.SGD(params = net.state_dict()["epsr.weight"], lr = lr, momentum = momentum, weight_decay = weight_decay)
    optimizer = torch.optim.SGD(net.parameters(), lr = lr, momentum = momentum, weight_decay = weight_decay)

    # 开始训练
    train_loss = []
    for epoch in range(epochs):

        optimizer.zero_grad()
        l = l2Loss(net(Etot), Esct)
        l.backward()
        optimizer.step()
        with torch.no_grad():
            train_loss.append(l.detach().item())
            print(f"epoch {epoch + 1}, loss {l.detach().item():f}")

    epsr_tensor = net.state_dict()["epsr.weight"].reshape(-1, mx, mz)
    epsr = epsr_tensor.detach()
    xomega_eps0 = 2 * 3.1415926535897931 * 3.0e8 * 8.854187467759278e-12
    epsr_real = torch.real(epsr).to("cpu").numpy()
    epsr_imag = (-xomega_eps0 * torch.imag(epsr)).to("cpu").numpy()
    with open(f"./parameters{train_num}.txt", 'w') as f:
        for i in range(mx):
            for j in range(mz):
                f.write(str(epsr_real[0, i, j]) + ' ' + str(epsr_imag[0, i, j]) + '\n') 
    with open(f"./loss{train_num}.txt", 'w') as f:
        for i in range(epochs):
            f.write(str(train_loss[i]) + '\n') 

if __name__ == "__main__":
    lr = [0.5]
    momentum = 0.0
    weight_decay = 0.00
    device = "cuda:0"
    epochs = 500
    train_num = len(lr)
    for i in range(train_num):
        train(i, lr[i], momentum, weight_decay, epochs, device)