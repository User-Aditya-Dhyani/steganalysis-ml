import numpy as np
a = np.load("data_preprocessed/train/g729a_0/Chinese80.npy")
print(a.shape)           # expected (100,15) or (frames,15)
print(a.dtype)           # int16
print(a)              # print first frame's 15 indices

import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))


import gc
torch.cuda.empty_cache()
gc.collect()
