import numpy as np
a = np.load("data_preprocessed/train/g729a_0/Chinese80.npy")
print(a.shape)           # expected (100,15) or (frames,15)
print(a.dtype)           # int16
print(a)              # print first frame's 15 indices
