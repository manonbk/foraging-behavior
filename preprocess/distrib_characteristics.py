#to get width length distributions in 2D

import numpy as np
import matplotlib.pyplot as plt
from trajectories.magic_loading import magic_load_trajectories
from interface import ask_open_tracking_file

filename = ask_open_tracking_file()
data=magic_load_trajectories(filename)
# data=data[data["frame"]>231891]
# data=data[data["frame"]<238445]
data = data.replace([np.inf, -np.inf], np.nan).dropna()

    
plt.figure(figsize=(8, 6))

plt.hist2d(
data["width"],
        data["length"],
        bins=50,
        cmap="viridis"
)

plt.colorbar(label="Nombre d'observations")
plt.xlabel("Width")
plt.ylabel("Length")
plt.title("2D Histogram: Width vs Length")

plt.tight_layout()
plt.show()
