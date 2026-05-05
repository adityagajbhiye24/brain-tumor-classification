import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from keras.models import load_model

model = load_model('../BrainTumor10Epochs.h5')

# let's test a "no tumor" image
image=cv2.imread('../pred/pred0.jpg') # or any other image from datasets/no
if image is None:
    print("Image not found. trying datasets/no")
    import os
    no_files = os.listdir('../datasets/no')
    if no_files:
        image = cv2.imread('../datasets/no/' + no_files[0])

image = Image.fromarray(image, 'RGB')
image = image.resize((64, 64))
image = np.array(image)
input_img = np.expand_dims(image, axis=0)

print("predicting...")
result = model.predict(input_img)
print("Result array:", result)
print("Type:", type(result))
