from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
import os

router = APIRouter()

DATA_PATH = "./data.tsv"
OUTPUT_DIR = "./api_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Load and pre-filter data once ----
df = pd.read_csv(DATA_PATH, sep="\t")
df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce")
df = df.dropna(subset=["created_utc"])
df = df[df["2_way_label"] == 1]   # keep only hoax posts


@router.get("/trend", summary="Get hoax trend graph")
def get_trend(
    freq: str = Query("D", description="Time frequency: D=daily, H=hourly, W=weekly")
):
    """
    Returns a PNG image of hoax counts over time.
    """
    ts = (
        df.set_index("created_utc")
        .resample(freq)
        .size()
        .reset_index(name="hoax_count")
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts["created_utc"], ts["hoax_count"], marker="o")
    ax.set_title("Hoax Trend Over Time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Hoax Count")
    ax.grid(True)

    file_path = os.path.join(OUTPUT_DIR, "trend.png")
    fig.tight_layout()
    fig.savefig(file_path)
    plt.close(fig)

    return FileResponse(file_path, media_type="image/png")


@router.get("/forecast", summary="Get hoax forecast graph")
def get_forecast(
    freq: str = Query("D", description="Time frequency: D=daily, H=hourly, W=weekly")
):
    """
    Returns a PNG image of Prophet forecast of hoax counts.
    """
    ts = (
        df.set_index("created_utc")
        .resample(freq)
        .size()
        .reset_index(name="hoax_count")
    )
    ts = ts.rename(columns={"created_utc": "ds", "hoax_count": "y"})

    if len(ts) < 2:
        return JSONResponse(
            {"error": "Not enough data points for forecasting."},
            status_code=400,
        )

    model = Prophet()
    model.fit(ts)

    future = model.make_future_dataframe(periods=30, freq=freq)
    forecast = model.predict(future)

    fig = model.plot(forecast)
    file_path = os.path.join(OUTPUT_DIR, "forecast.png")
    fig.savefig(file_path)
    plt.close(fig)

    return FileResponse(file_path, media_type="image/png")


@router.get("/top_subreddits", summary="Top subreddits by hoax posts")
def top_subreddits(limit: int = 10):
    counts = (
        df["subreddit"]
        .value_counts()
        .head(limit)
        .reset_index()
        .rename(columns={"index": "subreddit", "subreddit": "hoax_posts"})
    )
    return JSONResponse(counts.to_dict(orient="records"))


@router.get("/top_authors", summary="Top authors by hoax posts")
def top_authors(limit: int = 10):
    counts = (
        df["author"]
        .value_counts()
        .head(limit)
        .reset_index()
        .rename(columns={"index": "author", "author": "hoax_posts"})
    )
    return JSONResponse(counts.to_dict(orient="records"))
