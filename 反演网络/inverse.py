import torch
import torch.nn as nn
from scipy.io import loadmat

def assemble(Eytot, gejriyy, device, mx, mz, ntrtot, nrectot, batch_size = 1, dxz = 0.02*0.02, freq = 3.0e8, epsilon0 = 8.854187467759278e-12):
    
    xomega_eps0 = 2 * 3.1415926535897931 * freq * epsilon0
    Jcoef = torch.complex(torch.tensor([0.0], device = device), torch.tensor([1.0], device = device)) * dxz * xomega_eps0
    gejriyy = gejriyy[None,:,:,None,:]
    Eytot = Eytot[:,:,:,:,None]
    Solution = gejriyy * Eytot
    Solution = Solution.reshape(batch_size, mx * mz, ntrtot * nrectot)
    Solution = Solution.permute(0, 2, 1)

    matrixL = Jcoef * Solution

    return matrixL

class Inverse(nn.Module):
    
    def __init__(self, input_size, output_size, device = "cpu", **kwargs):
        super(Inverse, self).__init__(**kwargs)
        self.device = device
        self.mx, self.mz = input_size[0], input_size[1]
        self.nt, self.nr = output_size[0], output_size[1]

        # 读入格林函数Gri
        init_gejriyy = torch.tensor(loadmat('./gejriyy.mat')['gejriyy'], dtype = torch.complex64)

        # 定义权重并置入格林函数Gri
        self.gejriyy = nn.parameter.Parameter(data = init_gejriyy, requires_grad = False)
        self.epsr = nn.Linear(self.mx * self.mz, 1, bias = False, dtype = torch.complex64)
    
    def forward(self, X):

        # 组装矩阵
        kernel = assemble(X, self.gejriyy, self.device, self.mx, self.mz, self.nt, self.nr)
        
        # 计算散射场
        y = self.epsr(kernel)
        
        return y.reshape(-1, self.nt, self.nr)

if __name__ == "__main__":
    # 定义epsr初始化方式
    def init_weights(m):
        if type(m) == nn.Linear:
            # nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.weight)


    device = "cuda:0"
    net = Inverse((96, 96), (48, 48), device)
    net.apply(init_weights)
    net.to(device)
    for param in net.parameters():
        print(param)
    for param in net.parameters():
        print(param.device, param.dtype, param.shape)
    X = torch.zeros((1,96,96,48), dtype = torch.complex64, device = device)
    print(net(X).shape)