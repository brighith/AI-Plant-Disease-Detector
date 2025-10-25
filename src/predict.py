import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np
import os
import sys

# التحقق من وجود وسيط للصورة أو المجلد
if len(sys.argv) < 2:
    print("Please provide the path to an image or folder.")
    sys.exit()

input_path = sys.argv[1]

# تحميل أسماء الفئات تلقائيًا من مجلد التدريب
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1./255)
train_gen = datagen.flow_from_directory(
    "data/train",
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)
class_names = list(train_gen.class_indices.keys())
print("Detected classes:", class_names)

# تحميل النموذج المدرب
model = tf.keras.models.load_model("models/plant_disease_model.h5")

# دالة لتحضير الصورة
def load_and_preprocess_image(img_path):
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# التنبؤ بصورة واحدة
def predict_image(img_path):
    try:
        image = load_and_preprocess_image(img_path)
        pred = model.predict(image)
        pred_class = class_names[np.argmax(pred)]
        confidence = np.max(pred)
        print(f"Image: {os.path.basename(img_path)}, Prediction: {pred_class}, Confidence: {confidence*100:.2f}%")
    except Exception as e:
        print(f"Error processing {img_path}: {e}")

# التنبؤ على كل الصور في مجلد
if os.path.isdir(input_path):
    for img_name in os.listdir(input_path):
        img_path = os.path.join(input_path, img_name)
        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            predict_image(img_path)
else:
    predict_image(input_path)
