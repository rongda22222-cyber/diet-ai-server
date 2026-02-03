from fastapi import FastAPI, UploadFile, File, Form
from typing import Optional, List
from pydantic import BaseModel, Field
import base64
from openai import OpenAI

app = FastAPI()
client = OpenAI()

def bmr_mifflin(height_cm: float, weight_kg: float, age: int, sex: str) -> float:
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if sex == "male" else base - 161

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

class FoodItem(BaseModel):
    name: str
    estimated_grams: int
    calories_total: int
    confidence: float
    notes: Optional[str] = None

class MealEstimate(BaseModel):
    foods: List[FoodItem]
    meal_total_calories: int
    warnings: List[str] = []

def build_prompt():
    return "Estimate foods and calories from this meal photo."

def estimate_meal_from_image(image_bytes: bytes) -> MealEstimate:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{b64}"

    resp = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": build_prompt()},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Estimate this meal."},
                    {"type": "input_image", "image_url": data_url},
                ],
            },
        ],
        text_format=MealEstimate,
    )
    return resp.output_parsed

@app.get("/")
async def root():
    return {"ok": True}

@app.post("/meal/analyze")
async def analyze_meal(
    image: UploadFile = File(...),
    height_cm: float = Form(...),
    weight_kg: float = Form(...),
    age: int = Form(...),
    sex: str = Form(...),
    activity: float = Form(...),
    bites_per_meal: int = Form(12),
    eaten_percent: float = Form(100),
    bites: Optional[int] = Form(None),
):
    img = await image.read()

    ratio = clamp(eaten_percent / 100, 0, 1)
    if bites is not None:
        ratio = clamp(bites / bites_per_meal, 0, 1)

    est = estimate_meal_from_image(img)
    foods = [f.model_dump() for f in est.foods]
    total = est.meal_total_calories

    bmr = bmr_mifflin(height_cm, weight_kg, age, sex)
    tdee = bmr * activity

    eaten = total * ratio

    return {
        "foods": foods,
        "meal_total_calories": total,
        "used_eaten_ratio": ratio,
        "ratio_source": "bites" if bites else "percent",
        "eaten_calories": eaten,
        "bmr": bmr,
        "tdee": tdee,
        "tdee_percent": (eaten/tdee)*100 if tdee else None,
        "warnings": est.warnings,
    }
