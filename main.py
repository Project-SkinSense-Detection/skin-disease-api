from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
import io

from models.model_architecture import ImageClassifierModel, CustomConv, CustomDense
app = FastAPI()
model = tf.keras.models.load_model('models/best_model.keras', compile=False)
class_names = [
    'Acne',
    'Actinic Keratosis',
    'Basal Cell Carcinoma',
    'Chickenpox',
    'Dermato Fibroma',
    'Dyshidrotic Eczema',
    'Melanoma',
    'Nail Fungus',
    'Nevus',
    'Normal Skin',
    'Pigmented Benign Keratosis',
    'Ringworm',
    'Seborrheic Keratosis',
    'Squamous Cell Carcinoma',
    'Vascular Lesion'
]

@app.post("/predict")
async def predict_image(file: UploadFile=File(...)):
    contents = await file.read()
    img = tf.keras.utils.load_img(io.BytesIO(contents), target_size=(224, 224))

    img_array = tf.keras.utils.img_to_array(img)
    img_batch = tf.expand_dims(img_array, 0)  # Create batch axis

    logits = model(img_batch, training=False)
    probabilities = tf.nn.softmax(logits, axis=-1).numpy()[0]
    predicted_index = np.argmax(probabilities)

    top_3_indices = np.argsort(probabilities)[-3:][::-1]
    top_3_predictions = []
    for idx in top_3_indices:
        top_3_predictions.append({
            "class": class_names[idx],
            "confidence": float(probabilities[idx]*100)
        })
    return {
        "class": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]*100),
        "top_3_predictions": top_3_predictions
    }

def main():
    print("Hello from skin-disease!")


if __name__ == "__main__":
    main()
