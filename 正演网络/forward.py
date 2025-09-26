import torch
import torch.nn as nn
from scipy.io import loadmat

class Forward(nn.Module):
    def __init__(self, input_size, output_size, device = "cpu",  **kwargs):
        super(Forward, self).__init__(**kwargs)
        self.device = device
        self.mx, self.mz = input_size
        self.nt, self.nr = output_size

        # 格林函数矩阵索引
        index = torch.arange(self.mx)
        index_sort, _ = index.sort(descending = True)
        self.list = torch.cat((index_sort[:-1], index))

        # 读入格林函数Gii, 初始化权重
        # init_Etot = torch.normal(0, 1, (96, 96, 48), dtype = torch.complex64)
        init_Etot = torch.zeros((96, 96, 48), dtype = torch.complex64)
        # init_Etot = torch.tensor(loadmat('./Eyinc.mat')['Eyinc'], dtype = torch.complex64)
        init_gejiiyy = torch.tensor(loadmat('./gejiiyy.mat')['gejiiyy'], dtype = torch.complex64)

        # 定义权重并置入格林函数Gii
        self.Etot = nn.parameter.Parameter(data = init_Etot, requires_grad = True)
        self.gejiiyy = nn.parameter.Parameter(data = init_gejiiyy, requires_grad = False)

    def forward(self, X):
        jw = torch.complex(torch.tensor([0.0]), torch.tensor([2 * 3.1415926535897931 * 3.0e8 * 8.854187467759278e-12])).to(self.device)
        Jy = jw * self.Etot[None] * X[:,:,:,None]
        batch_size = X.shape[0]

        Esct = torch.zeros((batch_size, self.mx, self.mz, self.nt), dtype = torch.complex64).to(self.device)
        for i in range(self.mx):
            index_row = self.list[self.mx - 1 - i:2 * self.mx - 1 - i]
            gejriyy_temp = self.gejiiyy[index_row]
            for j in range(self.mz):
                index_col = self.list[self.mz - 1 - j:2 * self.mx - 1 - j]
                gejiiyy = gejriyy_temp[..., index_col]

                Esct[:,i,j,:] = 0.02 * 0.02 * (Jy * gejiiyy[None,:,:,None]).sum(dim = (1, 2))

        Eyinc = self.Etot[None] - Esct

        return Eyinc

if __name__ == "__main__":
    net = Forward((96,96),(48,48))
    X = torch.rand((1, 96, 96), dtype = torch.complex64)
    y = net(X)
    print(y)
    print(y.dtype, type(y), y.shape)