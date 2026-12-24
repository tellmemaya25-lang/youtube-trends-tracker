"""Run automated BERTopic trend analysis on data/trending_history.csv."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from bertopic import BERTopic
from bertopic.representation import MaximalMarginalRelevance
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

CSV_PATH = Path("data") / "trending_history.csv"
REPORTS_DIR = Path("reports")


def _topic_keywords(topic_model: BERTopic, topic_id: int, top_n: int = 5) -> str:
    words = topic_model.get_topic(topic_id)
    if not words:
        return ""
    return ", ".join(word for word, _ in words[:top_n])


def _write_markdown_report(
    report_path: Path,
    generated_utc: str,
    total_rows: int,
    unique_days: int,
    topic_stats: pd.DataFrame,
    has_barchart: bool,
    has_over_time: bool,
) -> None:
    lines = [
        "# YouTube Trends — Latest BERTopic Report",
        "",
        f"- **Generated (UTC):** `{generated_utc}`",
        f"- **Videos analyzed:** `{total_rows:,}` across `{unique_days}` day(s)",
        f"- **Topics found (excluding outliers):** `{len(topic_stats)}`",
        "",
    ]

    if topic_stats.empty:
        lines.append("No non-outlier topic clusters were found for the current dataset.")
    else:
        lines.extend(
            [
                "## Top Topics by Total Views",
                "",
                "| Topic | Keywords | Videos | Total Views | Avg Views | Sample Title |",
                "| ---: | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in topic_stats.head(15).itertuples(index=False):
            safe_title = str(row.sample_title).replace("|", "\\|").replace("\n", " ")
            safe_keywords = str(row.keywords).replace("|", "\\|")
            lines.append(
                f"| {row.topic} | {safe_keywords} | {row.video_count:,} | "
                f"{row.total_views:,} | {row.avg_views:,} | {safe_title} |"
            )

    lines.extend(["", "## Generated Artifacts", ""])
    lines.append("- `reports/topic_summary.csv`")
    if has_barchart:
        lines.append("- `reports/barchart.html`")
    if has_over_time:
        lines.append("- `reports/topics_over_time.html`")
    else:
        lines.append("- `reports/topics_over_time.html` *(generated once 2+ days are collected)*")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        print(f"Error: {CSV_PATH} does not exist or is empty.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        print(f"Error: {CSV_PATH} contains 0 rows.", file=sys.stderr)
        sys.exit(1)

    df["snapshot_utc"] = pd.to_datetime(df["snapshot_utc"], utc=True)
    df["text_for_nlp"] = df["text_for_nlp"].fillna("").astype(str)
    df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0).astype(int)

    docs = df["text_for_nlp"].tolist()
    timestamps = df["snapshot_utc"].dt.floor("D")
    unique_days = int(timestamps.nunique())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2"
    stop_words_env = os.environ.get("STOP_WORDS", "english").strip().lower()
    stop_words = None if stop_words_env in ("", "none") else stop_words_env

    print(f"Encoding {len(docs)} documents with {model_name} on {device}...")
    embedding_model = SentenceTransformer(model_name, device=device)
    embeddings = embedding_model.encode(docs, show_progress_bar=False)

    n_neighbors = min(10, max(2, len(docs) - 1))
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=3,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 2),
    )
    ctfidf_model = ClassTfidfTransformer(bm25_weighting=True)
    representation_model = MaximalMarginalRelevance(diversity=0.4)

    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
        nr_topics="auto",
    )

    topics, _ = topic_model.fit_transform(docs, embeddings)
    df["topic"] = topics

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    non_outliers = df[df["topic"] != -1]
    if non_outliers.empty:
        topic_stats = pd.DataFrame(
            columns=["topic", "keywords", "video_count", "total_views", "avg_views", "sample_title"]
        )
    else:
        topic_stats = (
            non_outliers.groupby("topic", as_index=False)
            .agg(
                video_count=("video_id", "count"),
                total_views=("views", "sum"),
                avg_views=("views", "mean"),
                sample_title=("title", "first"),
            )
            .sort_values("total_views", ascending=False)
        )
        topic_stats["avg_views"] = topic_stats["avg_views"].round(0).astype(int)
        topic_stats.insert(
            1,
            "keywords",
            topic_stats["topic"].map(lambda tid: _topic_keywords(topic_model, int(tid))),
        )

    summary_path = REPORTS_DIR / "topic_summary.csv"
    topic_stats.to_csv(summary_path, index=False, encoding="utf-8")

    has_barchart = False
    if not topic_stats.empty:
        fig_bar = topic_model.visualize_barchart(top_n_topics=min(10, len(topic_stats)))
        fig_bar.write_html(str(REPORTS_DIR / "barchart.html"))
        has_barchart = True

    has_over_time = False
    if unique_days > 1 and not topic_stats.empty:
        topics_over_time = topic_model.topics_over_time(docs, timestamps)
        fig_time = topic_model.visualize_topics_over_time(
            topics_over_time,
            top_n_topics=min(10, len(topic_stats)),
        )
        fig_time.write_html(str(REPORTS_DIR / "topics_over_time.html"))
        has_over_time = True

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_markdown_report(
        report_path=REPORTS_DIR / "latest_report.md",
        generated_utc=generated_utc,
        total_rows=len(df),
        unique_days=unique_days,
        topic_stats=topic_stats,
        has_barchart=has_barchart,
        has_over_time=has_over_time,
    )
    print(f"Wrote analysis reports to {REPORTS_DIR}/ ({len(topic_stats)} topics).")


if __name__ == "__main__":
    main()
