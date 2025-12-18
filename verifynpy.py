#import numpy as np
#a = np.load("data_preprocessed/train/g729a_0/Chinese80.npy")
#print(a.shape)           # expected (100,15) or (frames,15)
#print(a.dtype)           # int16
#print(a)              # print first frame's 15 indices

#import torch
#print(torch.cuda.is_available())
#print(torch.cuda.get_device_name(0))

import os

folder_path = "data_preprocessed/test/g729a_Steg"
file_count = sum(1 for fname in os.listdir(folder_path) if fname.endswith(".npy"))
print(f"Number of .npy files in {folder_path}: {file_count}")

#import shutil

#total, used, free = shutil.disk_usage("/")
#print(f"Total: {total // (2**30)} GB")
#print(f"Used: {used // (2**30)} GB")
#print(f"Free: {free // (2**30)} GB")
