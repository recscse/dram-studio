"""YouTube publisher: OAuth2 (localhost:5678), upload, comment, season archive, movie compilation."""
import csv
import os
import time

from common import ROOT, load_config, log, retry

SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
          "https://www.googleapis.com/auth/youtube.force-ssl"]
TOKEN = ROOT / "token.json"
LOG_CSV = ROOT / "episodes_log.csv"


def get_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES) if TOKEN.exists() else None
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception:  # noqa: BLE001
            creds = None
    if not creds or not creds.valid:
        cid, secret = os.environ.get("GOOGLE_CLIENT_ID"), os.environ.get("GOOGLE_CLIENT_SECRET")
        if not (cid and secret):
            raise RuntimeError("GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET missing from .env")
        config = {"installed": {
            "client_id": cid, "client_secret": secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost:5678/"],
        }}
        flow = InstalledAppFlow.from_client_config(config, SCOPES)
        creds = flow.run_local_server(port=5678, prompt="consent", access_type="offline")
        TOKEN.write_text(creds.to_json(), encoding="utf-8")
        log("Publisher: OAuth token saved to token.json")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


@retry(tries=3, delay=10, label="YouTube upload")
def _upload(yt, path, title, desc, privacy, tags=None):
    from googleapiclient.http import MediaFileUpload
    body = {"snippet": {"title": title[:100], "description": desc[:4900],
                        "tags": tags or ["shorts", "hindi drama", "thriller", "web series"],
                        "categoryId": "24", "defaultLanguage": "hi"},
            "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}}
    req = yt.videos().insert(part="snippet,status", body=body,
                             media_body=MediaFileUpload(str(path), mimetype="video/mp4",
                                                        chunksize=8 * 1024 * 1024, resumable=True))
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            log(f"Publisher: upload {int(status.progress() * 100)}%")
    return resp["id"]


@retry(tries=3, delay=10, label="YouTube comment")
def _comment(yt, video_id, text):
    yt.commentThreads().insert(part="snippet", body={"snippet": {
        "videoId": video_id, "topLevelComment": {"snippet": {"textOriginal": text}}}}).execute()


def _ensure_csv():
    if not LOG_CSV.exists():
        with LOG_CSV.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "episode", "title", "video_id", "url", "privacy", "file"])


def log_episode(ep, title, video_id, privacy, path):
    _ensure_csv()
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), ep, title, video_id,
                                f"https://youtube.com/shorts/{video_id}" if video_id else "", privacy, path])


def log_season_archive(season, title, genre, episodes):
    _ensure_csv()
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), f"S{season}_FINALE",
                                f"{title} ({genre}, {episodes} eps)", "", "", "archived", ""])


def publish(path, screenplay, episode, privacy="public"):
    cfg = load_config()
    is_short = str(cfg.get("aspect_ratio", "9:16")).strip() != "16:9"
    yt = get_service()
    desc = screenplay.get("youtube_description", "")
    if is_short and "#shorts" not in desc.lower():
        desc += "\n#shorts"
    vid = _upload(yt, path, screenplay["youtube_title"], desc, privacy)
    log(f"Publisher: uploaded https://youtube.com/shorts/{vid} ({privacy})")
    q = screenplay.get("pinned_comment_question")
    if q:
        try:
            _comment(yt, vid, q)
            log("Publisher: engagement comment posted (pin it manually in YouTube Studio; the API cannot pin).")
        except Exception as e:  # noqa: BLE001
            log(f"Publisher: comment failed ({e})")
    log_episode(episode, screenplay["youtube_title"], vid, privacy, path)
    return vid


def publish_compilation(path, title, desc, privacy="public"):
    yt = get_service()
    vid = _upload(yt, path, title, desc, privacy, tags=["hindi web series", "full movie", "indian drama", "compilation"])
    log(f"Publisher: uploaded compilation https://youtu.be/{vid} ({privacy})")
    log_episode("MOVIE_COMPILATION", title, vid, privacy, path)
    return vid
