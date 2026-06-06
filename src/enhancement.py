import cv2

image = cv2.imread("sample.jpeg",0)

blur = cv2.GaussianBlur(image,(5,5),0)

enhanced = cv2.equalizeHist(blur)

cv2.imshow("Enhanced",enhanced)
cv2.waitKey(0)