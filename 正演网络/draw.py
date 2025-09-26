
import torch
import random
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

Etot = torch.tensor(loadmat('./Etot.mat')['Etot'], dtype = torch.complex64)
Etot_pred = torch.tensor(loadmat('./Etot_pred.mat')['Etot_pred'], dtype = torch.complex64)
Eyinc_real = Etot.real.numpy()
Eyinc_imag = Etot.imag.numpy()
Eyinc_pred_real = Etot_pred.real.numpy()
Eyinc_pred_imag = Etot_pred.imag.numpy()

error = torch.square(torch.abs(Etot - Etot_pred)).mean()
print(error)

error = torch.square(torch.abs(Etot - Etot_pred))
object = error[35:60, 35:60, :].sum() / (48 * (60-35)**2)
background = (error.sum() - error[35:60, 35:60, :].sum()) / (48*(96*96-(60-35)**2))
print(object)
print(background)

x = np.linspace(1, 48, 48)
# i = random.sample(range(96), 20)
# j = random.sample(range(96), 20)
i = [5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95]
j = [5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95]
for index in range(len(i)):
    print(i[index], j[index])
    plt.plot(x, Eyinc_real[i[index],j[index],:], x, Eyinc_pred_real[i[index],j[index],:])
    plt.legend(["true","pred"])
    plt.show()

# for i in range(3):
#     plt.subplot(2,2,1)
#     plt.imshow(Eyinc_real[:,:,i])
#     plt.title("Eyinc_real")
#     plt.axis("off")
#     plt.subplot(2,2,2)
#     plt.imshow(Eyinc_imag[:,:,i])
#     plt.title("Eyinc_imag")
#     plt.axis("off")
#     plt.subplot(2,2,3)
#     plt.imshow(Eyinc_pred_real[:,:,i])
#     plt.title("Eyinc_real_pred")
#     plt.axis("off")
#     plt.subplot(2,2,4)
#     plt.imshow(Eyinc_pred_imag[:,:,i])
#     plt.title("Eyinc_imag_pred")
#     plt.axis("off")
#     plt.show()
