from skimage.feature import hog
import cv2

image = cv2.imread("sample.jpeg",0)
image = cv2.resize(image,(128,128))

features, hog_image = hog(
    image,
    visualize=True
)

print(features.shape)