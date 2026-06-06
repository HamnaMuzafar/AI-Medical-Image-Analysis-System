import cv2
import matplotlib.pyplot as plt

img = cv2.imread("sample.jpeg",0)

plt.imshow(img,cmap='hot')
plt.colorbar()
plt.title("Heatmap")
plt.show()