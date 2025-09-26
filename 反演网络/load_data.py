import h5py
import torch
import numpy as np

def load_data(device = "cpu"):

    f_h5 = h5py.File("./Etot.h5", 'r')
    g = f_h5["Etot"][:,:,:,:]
    f_h5.close()

    Esct_true = np.zeros([1, 48, 48, 2])
    with open("./Esct.txt") as f:
        for i in range(48):
            for j in range(48):
                data = f.readline().strip().split()
                Esct_true[0, i, j, 0] = float(data[0])
                Esct_true[0, i, j, 1] = float(data[1])
    f.close()

    Etot_real = torch.tensor(g[:,:,:,:48], dtype = torch.float32)
    Etot_imag = torch.tensor(g[:,:,:,48:], dtype = torch.float32)
    Esct_real = torch.tensor(Esct_true[:,:,:,0], dtype = torch.float32)
    Esct_imag = torch.tensor(Esct_true[:,:,:,1], dtype = torch.float32)

    Etot = torch.complex(Etot_real, Etot_imag)
    Esct = torch.complex(Esct_real, Esct_imag)
    
    Etot = Etot.to(device)
    Esct = Esct.to(device)
    return Etot, Esct

# from scipy.io import loadmat
# def load_data(device = "cpu"):

#     Etot = torch.tensor(loadmat('./Eyinc.mat')['Eyinc'], dtype = torch.complex64)[None]

#     Esct_true = np.zeros([1, 48, 48, 2])
#     with open("./Esct.txt") as f:
#         for i in range(48):
#             for j in range(48):
#                 data = f.readline().strip().split()
#                 Esct_true[0, i, j, 0] = float(data[0])
#                 Esct_true[0, i, j, 1] = float(data[1])
#     f.close()

#     Esct_real = torch.tensor(Esct_true[:,:,:,0], dtype = torch.float32)
#     Esct_imag = torch.tensor(Esct_true[:,:,:,1], dtype = torch.float32)

#     Esct = torch.complex(Esct_real, Esct_imag)
    
#     Etot = Etot.to(device)
#     Esct = Esct.to(device)
#     return Etot, Esct

# if __name__ == "__main__":
#     Etot, Esct = load_data()
#     print(Etot.shape, type(Etot), Etot.dtype, Etot.device)
#     print(Esct.shape, type(Esct), Esct.dtype, Esct.device)