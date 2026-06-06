import cv2

img = cv2.imread("sample.jpeg",0)

_, segmented = cv2.threshold(
    img,
    120,
    255,
    cv2.THRESH_BINARY
)

cv2.imshow("Segmented",segmented)
cv2.waitKey(0)