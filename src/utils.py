import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array

def load_and_preprocess_image(image_path, target_size=(224, 224)):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, target_size)
    image = img_to_array(image)
    image = image / 255.0
    return np.expand_dims(image, axis=0)
