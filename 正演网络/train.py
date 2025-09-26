import torch
import torch.nn as nn
import scipy.io as scio
from forward import Forward
from scipy.io import loadmat

def init_weights(m):
    if type(m) == nn.Linear:
        # nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.weight)

def l2Loss(y_hat, y):
    error = abs(y_hat - y)
    return torch.square(error).mean()

# def l2Loss(y_hat, y):
#     mask = torch.zeros((96,96,48))
#     mask[35:60, 35:60, :] = 1
#     mask = mask.to("cuda")
#     lamba = 0.995
#     error = torch.square(abs(y_hat - y))
#     object = lamba*error*mask
#     background = (1-lamba)*error*(1-mask)
#     return (object + background).mean()

def train(train_num, lr, momentum, weight_decay, epochs, device = "cpu", mx = 96, mz = 96, nt = 48, nr = 48):

    xomega_eps0 = 2 * 3.1415926535897931 * 3.0e8 * 8.854187467759278e-12
    sigma = torch.zeros((1,96,96), dtype = torch.float32)
    epsr = torch.zeros((1,96,96), dtype = torch.float32)
    sigma[:,35:60,35:60] = -0.005/xomega_eps0
    epsr[:,35:60,35:60] = 3.0
    X = torch.complex(epsr, sigma)
    y = torch.tensor(loadmat('./Eyinc.mat')['Eyinc'], dtype = torch.complex64)[None]
    X, y = X.to(device), y.to(device)
    net = Forward((96, 96), (48, 48), device)
    net.to(device)
    
    # # 权重初始化
    # net.apply(init_weights)

    # 定义学习率, 冲量以及权重衰减

    # optimizer = torch.optim.SGD(params = net.state_dict()["epsr.weight"], lr = lr, momentum = momentum, weight_decay = weight_decay)
    # optimizer = torch.optim.SGD(net.parameters(), lr = lr, momentum = momentum, weight_decay = weight_decay)
    optimizer = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = weight_decay)

    sche = torch.optim.lr_scheduler.StepLR(optimizer = optimizer, step_size = 50, gamma = 0.5)
    
    # 开始训练
    train_loss = []
    for epoch in range(epochs):

        optimizer.zero_grad()
        l = l2Loss(net(X), y)
        l.backward()
        optimizer.step()
        # sche.step()
        with torch.no_grad():
            train_loss.append(l.detach().item())
            print(f"epoch {epoch + 1}, loss {l.detach().item():f}")

    Etot = net.state_dict()["Etot"]
    Etot = Etot.to("cpu")
    Etot_numpy = Etot.detach().numpy()
    scio.savemat("./Etot_pred.mat", {"Etot_pred":Etot_numpy})
    with open(f"./loss{train_num}.txt", 'w') as f:
        for i in range(epochs):
            f.write(str(train_loss[i]) + '\n') 

if __name__ == "__main__":
    lr = [0.4]
    momentum = 0.0
    weight_decay = 0.0
    device = "cuda:0"
    epochs = 200
    train_num = len(lr)
    for i in range(train_num):
        train(i, lr[i], momentum, weight_decay, epochs, device)