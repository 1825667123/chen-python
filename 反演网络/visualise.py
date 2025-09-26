import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":

    epoch = 0
    epsr = np.zeros((96, 96))
    sigma = np.zeros((96, 96))
    with open(f"./parameters{epoch}.txt", 'r') as f:
        for i in range(96):
            for j in range(96):
                data = f.readline().strip().split()
                epsr[i, j] = float(data[0]) + 1.0
                sigma[i, j] = float(data[1])

    scatterer = np.zeros([96, 96, 2])
    scatterer[35:60,35:60,0] = 3.0
    scatterer[:,:,:1] += 1
    scatterer[35:60,35:60,1] = 0.005

    error_epsr = epsr - scatterer[:,:,0]
    error_sigma = sigma - scatterer[:,:,1]
    error1 = np.sqrt(np.sum(np.square(error_epsr))/np.sum(np.square(scatterer[:,:,0] - 1.0)))
    error2 = np.sqrt(np.sum(np.square(error_sigma))/np.sum(np.square(scatterer[:,:,1])))
    print("modelmisfit for epsr:", str(int(error1*100)) + '%')
    print("modelmisfit for sigma:", str(int(error2*100)) + '%')

    epsr_min = 1.0
    epsr_max = 4.5
    sigma_min = 0.0
    sigma_max = 0.007
    plt.subplot(2, 2, 1)
    plt.title("ture_epsr")
    plt.imshow(scatterer[:,:,0])
    plt.colorbar()
    plt.clim(epsr_min, epsr_max)
    plt.subplot(2, 2, 2)
    plt.title("true_sigma")
    plt.imshow(scatterer[:,:,1])
    plt.colorbar()
    plt.clim(sigma_min, sigma_max)
    plt.subplot(2, 2, 3)
    plt.title("vbim_epsr")
    plt.imshow(epsr)
    plt.colorbar()
    plt.clim(epsr_min, epsr_max)
    plt.subplot(2, 2, 4)
    plt.title("vbim_sigma")
    plt.imshow(sigma)
    plt.colorbar()
    plt.clim(sigma_min, sigma_max)
    plt.show()