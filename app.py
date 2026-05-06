# app.py
# FastAPI backend for MNIST Digit Recognition

import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

# Import training function in case model.pkl is missing
from model_train import train_model

app = FastAPI(title="MNIST Digit Recognizer API")

# Enable CORS for all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable for the model
model = None

@app.on_event("startup")
def load_model():
    global model
    model_path = 'model.pkl'
    
    if not os.path.exists(model_path):
        print("model.pkl not found. Training model automatically...")
        train_model()
    
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    print("Model loaded successfully.")

class PredictionRequest(BaseModel):
    # Expecting a flat list of 784 pixel values (for 28x28 image)
    pixels: List[float]

@app.get("/")
def read_root():
    return {"message": "MNIST Digit Recognizer API is running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert pixels to numpy array and reshape for the model
        data = np.array(request.pixels).reshape(1, -1)
        
        # Get prediction and probabilities
        prediction = model.predict(data)[0]
        probabilities = model.predict_proba(data)[0]
        confidence = float(np.max(probabilities))
        
        return {
            "prediction": str(prediction),
            "confidence": confidence
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

# For local development
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=3000)
