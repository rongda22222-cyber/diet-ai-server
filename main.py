import os
import base64
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
from openai import OpenAI


app = FastAPI()

# ✅ Render 환경변수에서 키를 읽어오게 고침 (중요)
# Render > Service > Environment 에 OPENAI_API_KEY 로 넣어야 함
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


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
    # ✅ 기본 리스트는 default_factory로 (공유버그 방지)
    warnings: List[str] = Field(default_factory=list)


def build_prompt() -> str:
    return "Estimate foods and calories from this meal photo."


def estimate_meal_from_image(image_bytes: bytes) -> MealEstimate:
    # ✅ 키 없으면 여기서 바로 안내 (500 대신 명확한 에러)
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is missing in environment variables (Render > Environment).",
        )

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{b64}"

    try:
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
    except Exception as e:
        # ✅ OpenAI 호출 실패를 500 Internal 대신 이유가 보이게
        raise HTTPException(status_code=502, detail=f"OpenAI request failed: {str(e)}")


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

    # ✅ Swagger에서 "Send empty value" 체크하면 빈 문자열이 들어오기도 해서
    #    문자열로 받고 우리가 직접 안전하게 변환
    bites_per_meal: Optional[str] = Form("12"),
    eaten_percent: Optional[str] = Form("100"),
    bites: Optional[str] = Form(None),
):
    img = await image.read()
    if not img:
        raise HTTPException(status_code=400, detail="No image uploaded.")

    # --- 안전한 숫자 변환 (빈값/None 대비) ---
    def to_int(val: Optional[str], default: int) -> int:
        if val is None:
            return default
        v = str(val).strip()
        if v == "":
            return default
        return int(v)

    def to_float(val: Optional[str], default: float) -> float:
        if val is None:
            return default
        v = str(val).strip()
        if v == "":
            return default
        return float(v)

    bites_per_meal_i = to_int(bites_per_meal, 12)
    eaten_percent_f = to_float(eaten_percent, 100.0)
    bites_i: Optional[int] = None
    if bites is not None and str(bites).strip() != "":
        bites_i = int(str(bites).strip())

    # --- 섭취 비율 계산 ---
    ratio = clamp(eaten_percent_f / 100.0, 0.0, 1.0)
    if bites_i is not None:
        ratio = clamp(bites_i / max(bites_per_meal_i, 1), 0.0, 1.0)

    # --- OpenAI 분석 ---
    est = estimate_meal_from_image(img)

    foods = [f.model_dump() for f in est.foods]
    total = est.meal_total_calories

    bmr = bmr_mifflin(height_cm, weight_kg, age, sex)
    tdee = bmr * activity
    eaten_cal = total * ratio

    return {
        "foods": foods,
        "meal_total_calories": total,
        "used_eaten_ratio": ratio,
        "ratio_source": "bites" if bites_i is not None else "percent",
        "eaten_calories": eaten_cal,
        "bmr": bmr,
        "tdee": tdee,
        "tdee_percent": (eaten_cal / tdee) * 100 if tdee else None,
        "warnings": est.warnings,
    }
