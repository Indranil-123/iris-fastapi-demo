from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel
import joblib
from fastapi.templating import Jinja2Templates

#import the mode
model = joblib.load('model/iris_model.pkl')
templates = Jinja2Templates(directory="templates")


#making the application
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

species = ['setosa', 'versicolor', 'virginica']

class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    
# @app.get("/")
# async def home(request:Request):
#     return templates.TemplateResponse("index.html", {"request": request})

@app.get("/")
async def home():
    return {"message": "Welcome to the Iris Flower Prediction API!"}

@app.post("/predict")
async def predict(data: IrisData):
    
    features = np.array([[data.sepal_length,
                          data.sepal_width,
                          data.petal_length,
                          data.petal_width]])
    
    prediction= model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    return {
        "prediction":species[int(prediction)],
        "confidence": round(max(probabilities) * 100, 2)
    }

