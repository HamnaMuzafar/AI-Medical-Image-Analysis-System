import cv2
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

model = load_model("medical_model.h5")

img = cv2.imread("sample.jpeg")
img = cv2.resize(img,(128,128))
img = img/255.0

prediction = model.predict(
    np.expand_dims(img,axis=0)
)

if prediction[0][0] > 0.5:
    print("PNEUMONIA DETECTED")
else:
    print("NORMAL")