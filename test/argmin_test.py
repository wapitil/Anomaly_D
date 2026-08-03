import numpy as np

array = [[1.0, 2.0, 3.0], [2.5, 1.7, 0.5]]

indices = np.argmin(array)

print(f"每一行的最小的编号{indices}")
