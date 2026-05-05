import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from keras.models import load_model
from keras.utils import normalize

model = load_model('../BrainTumor10Epochs.h5')

image = cv2.imread('../pred/pred0.jpg')
image = Image.fromarray(image, 'RGB')
image = image.resize((64, 64))
image_arr = np.array(image)
input_img = np.expand_dims(image_arr, axis=0)

print("predicting WITHOUT normalize...")
res_unnorm = model.predict(input_img)
print("Result unnorm:", res_unnorm)

print("\npredicting WITH normalize...")
# same as mainTrain.py: x = normalize(x, axis=1)
input_norm = normalize(input_img, axis=1)
res_norm = model.predict(input_norm)
print("Result norm:", res_norm)
