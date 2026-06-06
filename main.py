from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import json, os, base64, httpx
from datetime import date

app = FastAPI()

DATA_FILE = "data/lists.json"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

def load_data():
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_data(data):
    os.makedirs("data", exist_ok=True)
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

class Patient(BaseModel):
    id: str
    name: str
    dob: str
    gender: str
    bed: str
    notes: str = ""
    material: str = ""
    location: str = ""
    done: bool = False

class DayList(BaseModel):
    date: str
    ward: str = "5A"
    patients: list[Patient]

class CheckUpdate(BaseModel):
    patient_id: str
    done: bool

@app.get("/")
def root():
    return FileResponse("static/index.html")

@app.get("/api/list/{date_str}")
def get_list(date_str: str):
    data = load_data()
    if date_str not in data:
        raise HTTPException(status_code=404, detail="查無此日期")
    return data[date_str]

@app.get("/api/today")
def get_today():
    today = date.today().isoformat()
    data = load_data()
    if today not in data:
        raise HTTPException(status_code=404, detail="今日尚無清單")
    return data[today]

@app.post("/api/list")
def update_list(day: DayList):
    data = load_data()
    data[day.date] = day.model_dump()
    save_data(data)
    return {"ok": True, "count": len(day.patients)}

@app.patch("/api/list/{date_str}/check")
def update_check(date_str: str, update: CheckUpdate):
    data = load_data()
    if date_str not in data:
        raise HTTPException(status_code=404, detail="查無此日期")
    for p in data[date_str]["patients"]:
        if p["id"] == update.patient_id:
            p["done"] = update.done
            save_data(data)
            return {"ok": True}
    raise HTTPException(status_code=404, detail="查無病患")

@app.post("/api/ocr")
async def ocr(file: UploadFile = File(...)):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="未設定 GEMINI_API_KEY")
    image_data = await file.read()
    b64 = base64.standard_b64encode(image_data).decode()
    mime = file.content_type or "image/jpeg"
    today = date.today().isoformat()
    prompt = f"""這是一張病房換藥名單照片，請辨識所有病患並只回傳 JSON，不要任何說明文字：
{{
  "date": "{today}",
  "ward": "5A",
  "patients": [
    {{"id":"病歷號","name":"姓名","dob":"生日","gender":"男或女","bed":"床號","notes":"備註如MBD","material":"換藥材料","location":"特殊位置如在ICU那","done":false}}
  ]
}}"""
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}",
            json={"contents": [{"parts": [
                {"inline_data": {"mime_type": mime, "data": b64}},
                {"text": prompt}
            ]}]}
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=resp.text)
    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    raw = raw.replace("```json","").replace("```","").strip()
    try:
        parsed = json.loads(raw)
    except:
        raise HTTPException(status_code=422, detail=f"解析失敗: {raw[:200]}")
    day = DayList(**parsed)
    db = load_data()
    db[day.date] = day.model_dump()
    save_data(db)
    return {"ok": True, "date": day.date, "count": len(day.patients), "data": day.model_dump()}

app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
