"""Ứng dụng web Nhìn ảnh đoán trời - FastAPI + HTML/CSS/JS thuần, chạy offline."""
import csv, json, shutil
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).parent
RESULTS = ROOT.parent / "results"
DATA, STATIC = ROOT / "data", ROOT / "static"
PLOTLY = STATIC / "vendor" / "plotly.min.js"


def ensure_plotly():
    """Chép plotly.min.js từ gói pip 'plotly' vào static/vendor (một lần, không cần mạng)."""
    if PLOTLY.exists():
        return
    try:
        import plotly
        src = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        PLOTLY.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, PLOTLY)
    except Exception as e:  # pragma: no cover
        print(f"[CẢNH BÁO] Chưa có {PLOTLY}: {e}. Hãy chạy: pip install -r requirements.txt")


def read_csv(name):
    path = RESULTS / name if (RESULTS / name).exists() else DATA / name
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


from phan_tich import Model  # noqa: E402

MODEL = Model(DATA / "model.npz")
ensure_plotly()
app = FastAPI(title="Nhìn ảnh đoán trời")


@app.get("/api/data")
def api_data():
    return {
        "baseline": read_csv("baseline.csv"),
        "quet_k": read_csv("quet_k.csv"),
        "quet_k_pca": read_csv("quet_k_pca.csv"),
        "hang": read_csv("khao_sat_hang_matran.csv"),
        "pca": json.loads((DATA / "pca.json").read_text()),
        "confusion": json.loads((DATA / "confusion.json").read_text()),
        "p": 12288,
        "acc": MODEL.acc,
    }


@app.post("/api/analyze")
async def analyze(request: Request):
    """Nhận byte ảnh thô (không cần python-multipart) và trả % từng loại thời tiết + lý do."""
    try:
        return MODEL.predict_bytes(await request.body())
    except Exception:
        return JSONResponse({"error": "Không đọc được ảnh. Hãy chọn file JPG/PNG/WEBP."}, status_code=400)


@app.get("/api/samples")
def samples():
    return sorted(p.name for p in (STATIC / "samples").glob("*.jpg"))


@app.get("/api/sample/{name}")
def sample(name: str):
    from PIL import Image
    p = STATIC / "samples" / Path(name).name
    if not p.exists():
        return JSONResponse({"error": "Không có ảnh này."}, status_code=404)
    return MODEL.predict(Image.open(p))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
