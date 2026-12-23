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


if "width" not in data.columns or "length" not in data.columns:
        # Calcul des dimensions de la bounding box
        dim1 = (data["bbox-0"] - data["bbox-2"]).abs()
        dim2 = (data["bbox-1"] - data["bbox-3"]).abs()
        data["width"] = np.minimum(dim1, dim2)
        data["length"] = np.maximum(dim1, dim2)

data=data[data["width"]<200]
data=data[data["length"]<400]
plt.hist2d(data["width"],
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
