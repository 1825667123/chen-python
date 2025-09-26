import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    y = []
    epoch = 0
    is_log = True
    with open(f"./loss{epoch}.txt", 'r') as f:
        while(True):
            try:
                if(is_log):
                    data = np.log(float(f.readline().strip()))
                else:
                    data = float(f.readline().strip())
            except:
                break
            else:
                y.append(data)
    epochs = len(y)
    x = np.linspace(1, epochs, epochs)
    print(np.exp(np.min(y)))
    plt.plot(x, y)
    plt.show()