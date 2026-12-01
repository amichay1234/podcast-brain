import os
import json
import tempfile
import requests
import feedparser
from urllib.parse import urlparse, parse_qs
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApi
from google import genai
from google.genai import types
from supabase import create_client, Client

app = FastAPI()

# חיבור למסד הנתונים ול-Gemini דרך משתני הסביבה שיוגדרו ב-Vercel
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL", ""),
    os.environ.get("SUPABASE_KEY", "")
)
ai_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))
GEMINI_MODEL = "gemini-3.8-flash"


class InsightsAndRecs(BaseModel):
    key_insights: list[str] = Field(
        description="תובנות פיננסיות ועסקיות מרכזיות מהפרק - מה המשמעות, מה השתנה ולמה זה חשוב"
    )
    chapter_recommendations: list[str] = Field(
        description="המלצות, כללי אצבע או נקודות לבדיקה שעלו בפרק"
    )


class PodcastAnalysis(BaseModel):
    podcast_name: str = Field(description="שם הפודקאסט או הערוץ, למשל: ידע שווה כסף")
    episode_title: str = Field(description="כותרת הפרק המלאה")
    topic_tag: str = Field(
        description="קטגוריה אחת מתוך: שוק ההון, נדלן, מאקרו וריבית, מיסוי, פנסיה וגמל, קריפטו, כלכלת המשפחה"
    )
    detailed_summary: str = Field(
        description="סיכום מפורט, ארוך ומעמיק מאוד בפורמט Markdown של כל חלקי הפרק, כולל מספרים, מדדים, דוגמאות ונימוקים"
    )
    short_summary: str = Field(
        description="סיכום קצר ומזוקק בסוף הסיכום המפורט ב-3 עד 5 משפטים"
    )
    insights_and_recs: InsightsAndRecs


class SummarizeRequest(BaseModel):
    url: str


def extract_youtube_text(url: str) -> str:
    parsed = urlparse(url)
    video_id = parse_qs(parsed.query).get("v", [None])[0]
    if not video_id and "youtu.be" in url:
        video_id = parsed.path.lstrip("/")
    if not video_id:
        raise ValueError("לא הצלחתי לזהות את מזהה הסרטון ביוטיוב")

    languages = ["iw", "he", "en"]
    ytt_api = YouTubeTranscriptApi()

    if not hasattr(ytt_api, "fetch"):
        raise RuntimeError("מתודת fetch אינה קיימת בגרסת YouTubeTranscriptApi הנוכחית")

    fetched = ytt_api.fetch(video_id, languages=languages)
    parts = []
    for item in fetched:
        if hasattr(item, "text"):
            parts.append(item.text)
        elif isinstance(item, dict) and "text" in item:
            parts.append(item["text"])

    text = " ".join(parts).strip()
    if not text:
        raise ValueError("התקבל תמלול ריק")
    return text


def get_spotify_audio_url(spotify_url: str) -> tuple[str, str]:
    oembed_res = requests.get(
        f"https://open.spotify.com/oembed?url={spotify_url}", timeout=15
    ).json()
    full_title = oembed_res.get("title", "")

    search_term = full_title.split("-")[0].strip()
    itunes_res = requests.get(
        "https://itunes.apple.com/search",
        params={"term": search_term, "media": "podcast", "limit": 1},
        timeout=15
    ).json()

    if not itunes_res.get("results"):
        raise ValueError("לא נמצא פיד RSS ציבורי לפודקאסט הזה")

    feed_url = itunes_res["results"][0]["feedUrl"]
    podcast_name = itunes_res["results"][0]["collectionName"]

    feed = feedparser.parse(feed_url)
    for entry in feed.entries[:15]:
        if any(word in entry.title for word in full_title.split()[:3]):
            for link in entry.links:
                if "audio" in link.get("type", ""):
                    return link.href, f"{podcast_name} - {entry.title}"

    latest = feed.entries[0]
    for link in latest.links:
        if "audio" in link.get("type", ""):
            return link.href, f"{podcast_name} - {latest.title}"

    raise ValueError("לא נמצא קובץ שמע ב-RSS")


@app.post("/api/summarize")
def summarize_content(req: SummarizeRequest):
    url = req.url.strip()
    current_stage = "check_duplicate"

    # בדיקת כפילויות מול טבלת episodes
    existing = supabase.table("episodes").select("id").eq("source_url", url).execute()
    if existing.data:
        return {"status": "already_exists", "message": "הפרק הזה כבר קיים במאגר הסיכומים שלך."}

    prompt_instructions = """
    אתה אנליסט פיננסי בכיר. נתח את תוכן הפודקאסט או הסרטון הבא בעברית מקצועית, ברורה ותכליתית.
1. ב-detailed_summary: כתוב סיכום ארוך, מפורט ומקיף מאוד המחולק לכותרות משנה (Markdown), שמכסה את כל חלקי הפרק, המספרים, המדדים, הדוגמאות והנימוקים שהוצגו. אל תחסוך בפרטים.
2. ב-short_summary: כתוב סיכום קצר ומזוקק (שורה תחתונה) ב-3 עד 5 משפטים.
3. ב-insights_and_recs: חלץ את התובנות המרכזיות (מה המשמעות של הדברים ולמה זה חשוב) ואת ההמלצות/כללי האצבע שעלו בפרק.
    """

    tmp_path = None
    try:
        if "youtube.com" in url or "youtu.be" in url:
            current_stage = "youtube_transcript_or_uri"
            try:
                transcript_text = extract_youtube_text(url)
                contents_payload = f"{prompt_instructions}\n\nתמלול הפרק:\n{transcript_text}"
            except Exception:
                # אם יוטיוב חוסם שליפת תמלול משרת הענן, נעביר את הלינק ישירות ל-Gemini
                video_part = types.Part.from_uri(file_uri=url, mime_type="video/mp4")
                contents_payload = [video_part, prompt_instructions]

            current_stage = "gemini_generate_youtube"
            response = ai_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents_payload,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PodcastAnalysis,
                    temperature=0.2,
                ),
            )
        elif "spotify.com" in url:
            current_stage = "spotify_fetch_and_upload"
            audio_url, _ = get_spotify_audio_url(url)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
                audio_data = requests.get(audio_url, timeout=60).content
                tmp_file.write(audio_data)
                tmp_path = tmp_file.name

            uploaded_file = ai_client.files.upload(file=tmp_path)
            current_stage = "gemini_generate_spotify"
            response = ai_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[uploaded_file, prompt_instructions],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PodcastAnalysis,
                    temperature=0.2,
                ),
            )
        else:
            raise HTTPException(status_code=400, detail="כרגע המערכת תומכת בלינקים מיוטיוב ומספוטיפיי")

        current_stage = "parse_gemini_json"
        result_data = json.loads(response.text)

        current_stage = "supabase_upsert_podcast"
        clean_pod_name = result_data["podcast_name"].strip()
        pod_res = (
            supabase.table("podcasts")
            .upsert({"name": clean_pod_name}, on_conflict="name")
            .execute()
        )
        podcast_id = pod_res.data[0]["id"]

        current_stage = "supabase_insert_episode"
        supabase.table("episodes").insert(
            {
                "podcast_id": podcast_id,
                "episode_title": result_data["episode_title"].strip(),
                "source_url": url,
                "topic_tag": result_data["topic_tag"],
                "detailed_summary": result_data["detailed_summary"],
                "short_summary": result_data["short_summary"],
                "insights_and_recs": result_data["insights_and_recs"],
            }
        ).execute()

        return {"status": "success", "episode": result_data["episode_title"]}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage={current_stage} | error={str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)