import cv2 as cv
import numpy as np
import os
import matplotlib.pyplot as plt


path = r"C:\Users\Administrator\Desktop\street data\signs\traffic light"

files = os.listdir(path)

for file in files:
    img = cv.imread(os.path.join(path,file))
    cv.imshow("image",img)
    cv.waitKey(0)
    cv.destroyAllWindows()






















