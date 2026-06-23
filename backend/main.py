from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pickle
import tensorflow as tf
import numpy as np
from PIL import Image

# Create FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load spam model
spam_model = pickle.load(
    open("../models/spam_model.pkl", "rb")
)

# Load currency model
currency_model = tf.keras.models.load_model(
    "../models/currency_model.h5"
)

# Home route
@app.get("/")
def home():
    return {"message": "AI Shield Backend Running"}

# Scam Detection API
@app.get("/detect-scam/")
def detect_scam(message: str):

    prediction = spam_model.predict([message])[0]

    if prediction == 1:
        result = "Scam Message Detected"
    else:
        result = "Safe Message"

    return {
        "message": message,
        "prediction": result
    }

# Currency Detection API
@app.post("/detect-currency/")
async def detect_currency(
    file: UploadFile = File(...)
):

    image = Image.open(file.file)

    image = image.resize((128, 128))

    image = np.array(image) / 255.0

    image = np.expand_dims(image, axis=0)

    prediction = currency_model.predict(image)[0][0]

    if prediction > 0.5:
        result = "Real Currency"
    else:
        result = "Fake Currency"

    return {
        "prediction": result
    }