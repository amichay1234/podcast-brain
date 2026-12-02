import os
import re
import json
import time
import hmac
import tempfile
import requests
from difflib import SequenceMatcher
from urllib.parse import urlparse, parse_qs
from typing import Optional, Literal
from uuid import UUID
from datetime import datetime, timezone
from collections import Counter

from fastapi import FastAPI, HTTPException, Header, Depends, Query
from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApi
from google import genai
from google.genai import types
from supabase import create_client, Client

app = FastAPI()

# ---------------------------------------------------------------------------
# הגדרות
# ---------------------------------------------------------------------------
# שם המודל נקרא ממשתנה סביבה, כך שאפשר להחליף אותו ב-Vercel בלי לשנות קוד.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
# מודל גיבוי (אופציונלי): ישמש אם המודל הראשי עמוס גם אחרי כל הניסיונות החוזרים.
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "")

# מפתח גישה ל-endpoint. אם הוגדר, כל בקשה חייבת לכלול header בשם X-API-Key.
APP_API_KEY = os.environ.get("APP_API_KEY", "")

# מגבלת גודל לקובץ שמע שמורידים מספוטיפיי/RSS (בבתים).
MAX_AUDIO_BYTES = 80 * 1024 * 1024

YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
SPOTIFY_EPISODE_RE = re.compile(r"/episode/([A-Za-z0-9]+)")

_supabase: Optional[Client] = None
_ai_client: Optional[genai.Client] = None


def _require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"משתנה סביבה חסר: {name}")
    return value


def get_supabase() -> Client:
    global _supabase
    if _supabase is None:
        _supabase = create_client(_require_env("SUPABASE_URL"), _require_env("SUPABASE_KEY"))
    return _supabase


def get_ai_client() -> genai.Client:
    global _ai_client
    if _ai_client is None:
        _ai_client = genai.Client(api_key=_require_env("GEMINI_API_KEY"))
    return _ai_client


# ---------------------------------------------------------------------------
# מודלים
# ---------------------------------------------------------------------------
class InsightsAndRecs(BaseModel):
    key_insights: list[str] = Field(
        description="תובנות פיננסיות ועסקיות מרכזיות מהפרק - מה המשמעות, מה השתנה ולמה זה חשוב"
    )
    chapter_recommendations: list[str] = Field(
        description="המלצות, כללי אצבע או נקודות לבדיקה שעלו בפרק"
    )


class KPI(BaseModel):
    label: str = Field(description="שם קצר של המדד או המספר, למשל: מימון בנקאי מקסימלי")
    value: str = Field(description="הערך כפי שהוזכר בפרק, כולל יחידה, למשל: 70%-75% או 7,000 ש\"ח")
    context: str = Field(description="משפט קצר שמסביר למה המספר הזה חשוב או למה הוא מתייחס")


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
    kpis: list[KPI] = Field(
        description="המספרים, האחוזים והמדדים החשובים ביותר שהוזכרו בפרק (עד 8), לתצוגה כמדדי KPI"
    )


class SummarizeRequest(BaseModel):
    url: str


# ---------------------------------------------------------------------------
# נרמול לינקים (מונע כפילויות כמו youtu.be/X מול youtube.com/watch?v=X&t=30)
# ---------------------------------------------------------------------------
def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def is_youtube(url: str) -> bool:
    h = _host(url)
    return h == "youtu.be" or h == "youtube.com" or h.endswith(".youtube.com")


def is_spotify(url: str) -> bool:
    h = _host(url)
    return h == "spotify.com" or h.endswith(".spotify.com")


def extract_video_id(url: str) -> str:
    parsed = urlparse(url)
    host = _host(url)
    video_id = None

    if host == "youtu.be":
        video_id = parsed.path.lstrip("/").split("/")[0]
    else:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            m = re.match(r"^/(shorts|embed|live)/([^/?#]+)", parsed.path)
            if m:
                video_id = m.group(2)

    if not video_id or not YOUTUBE_ID_RE.match(video_id):
        raise ValueError("לא הצלחתי לזהות את מזהה הסרטון ביוטיוב")
    return video_id


def normalize_url(url: str) -> str:
    if is_youtube(url):
        return f"https://www.youtube.com/watch?v={extract_video_id(url)}"
    if is_spotify(url):
        m = SPOTIFY_EPISODE_RE.search(urlparse(url).path)
        if not m:
            raise ValueError("הלינק של ספוטיפיי חייב להיות לינק לפרק (episode)")
        return f"https://open.spotify.com/episode/{m.group(1)}"
    raise ValueError("כרגע המערכת תומכת בלינקים מיוטיוב ומספוטיפיי")


# ---------------------------------------------------------------------------
# שליפת תוכן
# ---------------------------------------------------------------------------
def extract_youtube_text(video_id: str) -> str:
    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id, languages=["iw", "he", "en"])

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


def fetch_youtube_metadata(video_id: str) -> dict:
    """שולף שם ערוץ וכותרת אמיתיים מ-oEmbed של יוטיוב (בלי מפתח).
    אם נכשל - מחזיר מילון ריק, והקוד ישתמש במה שהמודל הפיק."""
    try:
        res = requests.get(
            "https://www.youtube.com/oembed",
            params={
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "format": "json",
            },
            timeout=10,
        )
        if res.status_code != 200:
            return {}
        data = res.json()
        return {
            "channel": (data.get("author_name") or "").strip(),
            "title": (data.get("title") or "").strip(),
        }
    except Exception:
        return {}


def get_spotify_audio_url(spotify_url: str) -> tuple[str, str, str]:
    """מאתר את קובץ השמע של פרק מספוטיפיי דרך חיפוש פרקים ב-iTunes.
    אם אין התאמה טובה בכותרת - זורק שגיאה, ולא שומר פרק אחר בטעות."""
    oembed = requests.get(
        "https://open.spotify.com/oembed", params={"url": spotify_url}, timeout=15
    ).json()
    episode_title = (oembed.get("title") or "").strip()
    if not episode_title:
        raise ValueError("לא הצלחתי לקרוא את כותרת הפרק מספוטיפיי")

    results = requests.get(
        "https://itunes.apple.com/search",
        params={
            "term": episode_title,
            "media": "podcast",
            "entity": "podcastEpisode",
            "limit": 10,
        },
        timeout=15,
    ).json().get("results", [])

    best, best_score = None, 0.0
    for r in results:
        if not r.get("episodeUrl"):
            continue
        score = SequenceMatcher(
            None, episode_title.lower(), (r.get("trackName") or "").lower()
        ).ratio()
        if score > best_score:
            best, best_score = r, score

    if not best or best_score < 0.8:
        raise ValueError(
            "לא נמצאה התאמה מדויקת לפרק ב-RSS ציבורי (ייתכן שהפרק בלעדי לספוטיפיי)"
        )

    return (
        best["episodeUrl"],
        (best.get("collectionName") or "").strip(),
        (best.get("trackName") or "").strip(),
    )


def download_audio(audio_url: str) -> str:
    """מוריד קובץ שמע ל-/tmp בהזרמה, עם מגבלת גודל. מחזיר נתיב לקובץ."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    try:
        size = 0
        with requests.get(audio_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                size += len(chunk)
                if size > MAX_AUDIO_BYTES:
                    raise ValueError("קובץ השמע גדול מדי לעיבוד")
                tmp.write(chunk)
        tmp.close()
        return tmp.name
    except Exception:
        tmp.close()
        if os.path.exists(tmp.name):
            os.remove(tmp.name)
        raise


def wait_until_active(uploaded_file, timeout_seconds: int = 120):
    """ממתין שהקובץ שהועלה ל-Gemini יסיים עיבוד לפני השימוש בו."""
    client = get_ai_client()
    deadline = time.time() + timeout_seconds
    current = uploaded_file
    while time.time() < deadline:
        state = getattr(getattr(current, "state", None), "name", "ACTIVE")
        if state == "ACTIVE":
            return current
        if state == "FAILED":
            raise RuntimeError("עיבוד הקובץ ב-Gemini נכשל")
        time.sleep(3)
        current = client.files.get(name=current.name)
    raise TimeoutError("הקובץ לא הפך ל-ACTIVE בזמן")


# ---------------------------------------------------------------------------
# קריאה ל-Gemini עם Retry וגיבוי
# ---------------------------------------------------------------------------
def _is_transient(err: Exception) -> bool:
    s = str(err)
    return any(
        marker in s
        for marker in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
    ) or "high demand" in s.lower()


def generate_with_retry(contents_payload, prompt_instructions: str, max_retries: int = 3):
    models = [GEMINI_MODEL]
    if GEMINI_FALLBACK_MODEL and GEMINI_FALLBACK_MODEL != GEMINI_MODEL:
        models.append(GEMINI_FALLBACK_MODEL)

    last_error: Optional[Exception] = None
    for model_name in models:
        delay = 2
        for attempt in range(max_retries):
            try:
                response = get_ai_client().models.generate_content(
                    model=model_name,
                    contents=contents_payload,
                    config=types.GenerateContentConfig(
                        system_instruction=prompt_instructions,
                        response_mime_type="application/json",
                        response_schema=PodcastAnalysis,
                        temperature=0.2,
                    ),
                )
                return response, model_name
            except Exception as e:
                last_error = e
                if not _is_transient(e):
                    raise
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    delay *= 2
        # הניסיונות על המודל הזה נגמרו - עוברים למודל הגיבוי (אם יש)
    raise last_error  # type: ignore[misc]


PROMPT_INSTRUCTIONS = """
אתה אנליסט פיננסי בכיר. נתח את תוכן הפודקאסט או הסרטון הבא בעברית מקצועית, ברורה ותכליתית.
1. ב-detailed_summary: כתוב סיכום ארוך, מפורט ומקיף מאוד המחולק לכותרות משנה (Markdown), שמכסה את כל חלקי הפרק, המספרים, המדדים, הדוגמאות והנימוקים שהוצגו. אל תחסוך בפרטים.
2. ב-short_summary: כתוב סיכום קצר ומזוקק (שורה תחתונה) של 3 עד 5 משפטים קצרים. כל משפט עד כ-25 מילים.
3. ב-insights_and_recs: חלץ את התובנות המרכזיות (מה המשמעות של הדברים ולמה זה חשוב) ואת ההמלצות/כללי האצבע שעלו בפרק. כל המלצה תנוסח כצעד פעולה קצר וברור.
4. ב-kpis: חלץ עד 8 מספרים, אחוזים או מדדים חשובים שהוזכרו בפרק בפועל. אל תמציא מספרים שלא נאמרו. לכל אחד תן שם קצר, ערך כפי שנאמר, והסבר קצר להקשר.
"""


# ---------------------------------------------------------------------------
# ה-endpoint
# ---------------------------------------------------------------------------
def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """אימות פשוט: אם הוגדר APP_API_KEY ב-Vercel, חובה לשלוח אותו ב-header בשם X-API-Key.
    משמש את כל ה-endpoints (כתיבה, קריאה ועדכון)."""
    if APP_API_KEY:
        if not x_api_key or not hmac.compare_digest(
            x_api_key.encode("utf-8"), APP_API_KEY.encode("utf-8")
        ):
            raise HTTPException(status_code=401, detail="מפתח גישה לא תקין")


@app.post("/api/summarize")
def summarize_content(
    req: SummarizeRequest,
    _auth: None = Depends(verify_api_key),
):

    current_stage = "normalize_url"
    tmp_path = None
    uploaded_file = None

    try:
        try:
            url = normalize_url(req.url.strip())
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        supabase = get_supabase()

        current_stage = "check_duplicate"
        existing = supabase.table("episodes").select("id").eq("source_url", url).execute()
        if existing.data:
            return {"status": "already_exists", "message": "הפרק הזה כבר קיים במאגר הסיכומים שלך."}

        if is_youtube(url):
            current_stage = "youtube_transcript_or_uri"
            video_id = extract_video_id(url)
            try:
                transcript_text = extract_youtube_text(video_id)
                contents_payload = f"תמלול הפרק:\n{transcript_text}"
            except Exception:
                # יוטיוב חוסם לעיתים שליפת תמלול משרתי ענן - מעבירים את הלינק ישירות ל-Gemini
                video_part = types.Part.from_uri(file_uri=url, mime_type="video/mp4")
                contents_payload = [video_part, "נתח את הסרטון המצורף."]

            current_stage = "youtube_metadata"
            yt_meta = fetch_youtube_metadata(video_id)
            channel_name = yt_meta.get("channel") or None
            real_title = yt_meta.get("title") or None

            current_stage = "gemini_generate_youtube"
            response, used_model = generate_with_retry(contents_payload, PROMPT_INSTRUCTIONS)
        else:
            current_stage = "spotify_find_audio"
            audio_url, show_name, episode_name = get_spotify_audio_url(url)
            channel_name = show_name or None
            real_title = episode_name or None

            current_stage = "spotify_download_audio"
            tmp_path = download_audio(audio_url)

            current_stage = "gemini_upload_audio"
            uploaded_file = get_ai_client().files.upload(file=tmp_path)
            uploaded_file = wait_until_active(uploaded_file)

            current_stage = "gemini_generate_spotify"
            response, used_model = generate_with_retry(
                [uploaded_file, "נתח את קובץ השמע המצורף."], PROMPT_INSTRUCTIONS
            )

        current_stage = "parse_gemini_json"
        if not response.text:
            raise ValueError("Gemini לא החזיר טקסט (ייתכן שהתוכן נחסם)")
        result_data = json.loads(response.text)

        current_stage = "supabase_upsert_podcast"
        # עדיפות לשם הערוץ האמיתי מהמקור; אם אין - מה שהמודל הפיק
        clean_pod_name = (channel_name or result_data["podcast_name"]).strip()
        pod_res = (
            supabase.table("podcasts")
            .upsert({"name": clean_pod_name}, on_conflict="name")
            .execute()
        )
        podcast_id = pod_res.data[0]["id"]

        current_stage = "supabase_insert_episode"
        final_title = (real_title or result_data["episode_title"]).strip()
        try:
            ep_res = supabase.table("episodes").insert(
                {
                    "podcast_id": podcast_id,
                    "episode_title": final_title,
                    "source_url": url,
                    "topic_tag": result_data["topic_tag"],
                    "detailed_summary": result_data["detailed_summary"],
                    "short_summary": result_data["short_summary"],
                    "insights_and_recs": result_data["insights_and_recs"],
                    "kpis": result_data.get("kpis", []),
                }
            ).execute()
        except Exception as e:
            # אם הוגדר UNIQUE על source_url ושתי בקשות רצו במקביל
            if "duplicate" in str(e).lower() or "23505" in str(e):
                return {"status": "already_exists", "message": "הפרק הזה כבר קיים במאגר הסיכומים שלך."}
            raise

        # שמירת המלצות כמשימות לביצוע. אם נכשל - הפרק כבר שמור, ולכן לא מפילים את הבקשה.
        current_stage = "supabase_insert_action_items"
        action_items_saved = 0
        action_items_error = None
        try:
            episode_id = ep_res.data[0]["id"]
            recs = [
                r.strip()
                for r in result_data["insights_and_recs"].get("chapter_recommendations", [])
                if isinstance(r, str) and r.strip()
            ]
            if recs:
                supabase.table("action_items").insert(
                    [{"episode_id": episode_id, "text": r} for r in recs]
                ).execute()
                action_items_saved = len(recs)
        except Exception as e:
            action_items_error = str(e)

        usage = getattr(response, "usage_metadata", None)
        tokens = {
            "input": getattr(usage, "prompt_token_count", None),
            "output": getattr(usage, "candidates_token_count", None),
            "thinking": getattr(usage, "thoughts_token_count", None),
        }

        result = {
            "status": "success",
            "episode": final_title,
            "podcast": clean_pod_name,
            "model": used_model,
            "tokens": tokens,
            "kpis_saved": len(result_data.get("kpis", [])),
            "action_items_saved": action_items_saved,
        }
        if action_items_error:
            result["action_items_error"] = action_items_error
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"stage={current_stage} | error={str(e)}"
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        if uploaded_file is not None:
            try:
                get_ai_client().files.delete(name=uploaded_file.name)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Endpoints לקריאה ולעדכון (עבור המסך)
# ---------------------------------------------------------------------------
EPISODE_LIST_FIELDS = (
    "id, episode_title, source_url, topic_tag, short_summary, kpis, "
    "created_at, podcast_id, podcasts(name)"
)


class ActionItemUpdate(BaseModel):
    status: Literal["todo", "done"]


@app.get("/api/episodes")
def list_episodes(
    podcast_id: Optional[UUID] = None,
    topic: Optional[str] = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    _auth: None = Depends(verify_api_key),
):
    """רשימת פרקים (בלי הסיכום המפורט), מהחדש לישן. אפשר לסנן לפי פודקאסט או נושא."""
    try:
        q = get_supabase().table("episodes").select(EPISODE_LIST_FIELDS)
        if podcast_id:
            q = q.eq("podcast_id", str(podcast_id))
        if topic:
            q = q.eq("topic_tag", topic)
        res = q.order("created_at", desc=True).range(offset, offset + limit - 1).execute()
        return {"episodes": res.data, "limit": limit, "offset": offset}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage=list_episodes | error={str(e)}")


@app.get("/api/episodes/{episode_id}")
def get_episode(episode_id: UUID, _auth: None = Depends(verify_api_key)):
    """פרק בודד במלואו, כולל הסיכום המפורט והמשימות שלו."""
    try:
        sb = get_supabase()
        ep = (
            sb.table("episodes")
            .select("*, podcasts(name)")
            .eq("id", str(episode_id))
            .execute()
        )
        if not ep.data:
            raise HTTPException(status_code=404, detail="הפרק לא נמצא")
        tasks = (
            sb.table("action_items")
            .select("id, text, status, created_at, completed_at")
            .eq("episode_id", str(episode_id))
            .order("created_at")
            .execute()
        )
        return {"episode": ep.data[0], "action_items": tasks.data}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage=get_episode | error={str(e)}")


@app.get("/api/podcasts")
def list_podcasts(_auth: None = Depends(verify_api_key)):
    """רשימת הפודקאסטים עם מספר הפרקים של כל אחד (לפילוח)."""
    try:
        sb = get_supabase()
        pods = (
            sb.table("podcasts")
            .select("id, name, platform, created_at")
            .order("name")
            .execute()
            .data
        )
        eps = sb.table("episodes").select("podcast_id").execute().data
        counts = Counter(e["podcast_id"] for e in eps)
        for pod in pods:
            pod["episode_count"] = counts.get(pod["id"], 0)
        return {"podcasts": pods}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage=list_podcasts | error={str(e)}")


@app.get("/api/action-items")
def list_action_items(
    status: Optional[Literal["todo", "done"]] = None,
    episode_id: Optional[UUID] = None,
    _auth: None = Depends(verify_api_key),
):
    """רשימת משימות עם שם הפרק והפודקאסט. אפשר לסנן לפי סטטוס או פרק."""
    try:
        q = (
            get_supabase()
            .table("action_items")
            .select(
                "id, text, status, created_at, completed_at, episode_id, "
                "episodes(episode_title, podcasts(name))"
            )
        )
        if status:
            q = q.eq("status", status)
        if episode_id:
            q = q.eq("episode_id", str(episode_id))
        res = q.order("created_at", desc=True).execute()
        return {"action_items": res.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage=list_action_items | error={str(e)}")


@app.patch("/api/action-items/{item_id}")
def update_action_item(
    item_id: UUID,
    body: ActionItemUpdate,
    _auth: None = Depends(verify_api_key),
):
    """סימון משימה כבוצעה (done) או החזרה לממתינה (todo)."""
    try:
        completed_at = (
            datetime.now(timezone.utc).isoformat() if body.status == "done" else None
        )
        res = (
            get_supabase()
            .table("action_items")
            .update({"status": body.status, "completed_at": completed_at})
            .eq("id", str(item_id))
            .execute()
        )
        if not res.data:
            raise HTTPException(status_code=404, detail="המשימה לא נמצאה")
        return {"action_item": res.data[0]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage=update_action_item | error={str(e)}")


@app.get("/api/stats")
def get_stats(_auth: None = Depends(verify_api_key)):
    """נתוני סיכום לדשבורד: פרקים לפי פודקאסט ונושא, והתקדמות משימות."""
    try:
        sb = get_supabase()
        eps = sb.table("episodes").select("id, topic_tag, podcasts(name)").execute().data
        tasks = sb.table("action_items").select("status").execute().data

        by_podcast = Counter((e.get("podcasts") or {}).get("name", "לא ידוע") for e in eps)
        by_topic = Counter(e.get("topic_tag") or "לא ידוע" for e in eps)

        done = sum(1 for t in tasks if t["status"] == "done")
        total = len(tasks)
        return {
            "total_episodes": len(eps),
            "by_podcast": [{"podcast": k, "episodes": v} for k, v in by_podcast.most_common()],
            "by_topic": [{"topic": k, "episodes": v} for k, v in by_topic.most_common()],
            "action_items": {
                "total": total,
                "todo": total - done,
                "done": done,
                "completion_rate": round(100 * done / total, 1) if total else 0,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"stage=get_stats | error={str(e)}")
        # v3
