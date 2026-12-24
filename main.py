from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path

import joblib
import numpy as np
import json
import re
import uvicorn


# 1. Initialize FastAPI
app = FastAPI(
    title="Customer Support Ticket Classification",
    description="Predict customer support departments using NLP",
    version="1.0"
)


# 2. Define model directory
MODEL_PATH = Path(__file__).resolve().parent / "model"


# 3. Load trained model
model = joblib.load(MODEL_PATH / "classifier.joblib")


# 4. Load model configuration
with open(MODEL_PATH / "routing.json", "r", encoding="utf-8") as file:
    config = json.load(file)

labels = config["labels"]
threshold = config["threshold"]


print("Model loaded successfully")
print("Model:", config["name"])
print("Total categories:", len(labels))
print("Confidence threshold:", threshold)


# 5. Define request schema
class Ticket(BaseModel):
    text: str


# 6. Text preprocessing
def clean_text(text):

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)

    text = re.sub(r"\S+@\S+", " email ", text)

    text = " ".join(text.split())

    return text


# 7. Home endpoint
@app.get("/")
def home():

    return {
        "message": "Customer Support Ticket Classification API",
        "status": "Running",
        "model": config["name"],
        "total_categories": len(labels)
    }


# 8. Prediction endpoint
@app.post("/predict")
def predict(ticket: Ticket):

    # Clean input text
    cleaned_text = clean_text(ticket.text)

    # Validate input
    if not cleaned_text:
        raise HTTPException(
            status_code=422,
            detail="Ticket text cannot be empty"
        )

    # Predict probabilities
    probabilities = model.predict_proba([cleaned_text])[0]

    # Find highest probability index
    predicted_index = int(np.argmax(probabilities))

    # Get predicted department
    category = labels[int(model.classes_[predicted_index])]

    # Get confidence score
    confidence = float(np.max(probabilities))

    # Flag low-confidence predictions
    manual_review = confidence < threshold

    # Return prediction
    return {
        "ticket": ticket.text,
        "predicted_category": category,
        "confidence_score": round(confidence, 4),
        "confidence_percentage": f"{confidence * 100:.2f}%",
        "manual_review": manual_review
    }


# 9. Run the server
if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )