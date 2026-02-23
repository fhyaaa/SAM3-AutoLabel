from PIL import Image
import os
from glob import glob

img_list = glob(os.path.join('/media/fhy/F662E15E62E123D9/FishPose_det/rectified_images', '*.jpg'))

for img in img_list:
    i = Image.open(img)
    print(i.size)
