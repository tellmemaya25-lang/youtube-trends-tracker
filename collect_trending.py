"""Collect daily YouTube trending video metadata and append it to a CSV log."""

from __future__ import annotations

import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from googleapiclient.discovery import build

CSV_PATH = Path("data") / "trending_history.csv"
FIELDNAMES = [
    "snapshot_utc",
    "region_code",
    "video_id",
    "title",
    "channel",
    "category_id",
    "published_at",
    "views",
    "likes",
    "comments",
    "text_for_nlp",
]


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _parse_max_videos(raw_value: str) -> int:
    try:
        parsed = int(raw_value)
    except ValueError:
        print(
            f"Error: MAX_VIDEOS must be a positive integer, got {raw_value!r}.",
            file=sys.stderr,
        )
        sys.exit(1)
    if parsed <= 0:
        print(
            f"Error: MAX_VIDEOS must be greater than 0, got {parsed}.",
            file=sys.stderr,
        )
        sys.exit(1)
    return parsed


def fetch_trending_videos(
    api_key: str,
    region_code: str,
    max_videos: int,
    snapshot_utc: str,
) -> list[dict[str, object]]:
    youtube = build("youtube", "v3", developerKey=api_key)
    rows: list[dict[str, object]] = []
    next_page_token: str | None = None

    while len(rows) < max_videos:
        batch_size = min(50, max_videos - len(rows))
        request = youtube.videos().list(
            part="snippet,statistics",
            chart="mostPopular",
            regionCode=region_code,
            maxResults=batch_size,
            pageToken=next_page_token,
        )
        response = request.execute()
        items = response.get("items", [])
        if not items:
            break

        for item in items:
            snippet = item.get("snippet") or {}
            stats = item.get("statistics") or {}

            title = str(snippet.get("title") or "").strip()
            raw_tags = snippet.get("tags") or []
            tags = ", ".join(str(tag).strip() for tag in raw_tags[:10] if str(tag).strip())
            text_for_nlp = f"{title} | {tags}".strip(" |")

            rows.append(
                {
                    "snapshot_utc": snapshot_utc,
                    "region_code": region_code,
                    "video_id": str(item.get("id") or ""),
                    "title": title,
                    "channel": str(snippet.get("channelTitle") or ""),
                    "category_id": str(snippet.get("categoryId") or ""),
                    "published_at": str(snippet.get("publishedAt") or ""),
                    "views": _safe_int(stats.get("viewCount"), 0),
                    "likes": _safe_int(stats.get("likeCount"), 0),
                    "comments": _safe_int(stats.get("commentCount"), 0),
                    "text_for_nlp": text_for_nlp,
                }
            )
            if len(rows) >= max_videos:
                break

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    return rows


def append_rows(csv_path: Path, rows: list[dict[str, object]]) -> int:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main() -> None:
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: YOUTUBE_API_KEY environment variable is missing or empty.",
            file=sys.stderr,
        )
        sys.exit(1)

    region_code = os.environ.get("REGION_CODE", "US").strip() or "US"
    max_videos = _parse_max_videos(os.environ.get("MAX_VIDEOS", "200").strip() or "200")
    snapshot_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows = fetch_trending_videos(
        api_key=api_key,
        region_code=region_code,
        max_videos=max_videos,
        snapshot_utc=snapshot_utc,
    )
    appended = append_rows(CSV_PATH, rows)
    print(f"Appended {appended} rows to {CSV_PATH} ({region_code} @ {snapshot_utc}).")


if __name__ == "__main__":
    main()
