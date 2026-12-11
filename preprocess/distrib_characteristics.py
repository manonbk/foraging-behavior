#to get width length distributions in 2D

import numpy as np
import matplotlib.pyplot as plt
from trajectories.magic_loading import magic_load_trajectories


data=magic_load_trajectories(r"C:\Users\ISIR2026039\Desktop\recordings\20261207_single_cell\tracking\left_tracking_strict_wd\left_tracking_20.0_fps_1_um_dust_removed_wd_strict.tsv")
#data=data[data["frame"]<10*60*20]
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