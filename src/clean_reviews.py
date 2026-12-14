#!/usr/bin/env python3
"""Clean and audit a JD iPhone review export.

The script is intentionally self-contained and only needs pandas. It keeps
provenance labels explicit so that synthetic or paraphrased rows are never
silently treated as independent, real user reviews.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ("评论ID", "评论内容", "评论日期", "数据性质")
INPUT_COLUMNS = (
    "评论ID",
    "SKU",
    "星级",
    "评论日期",
    "评论内容",
    "数据性质",
    "来源记录ID",
)
CLEAN_COLUMNS = (
    "评论ID",
    "SKU",
    "星级",
    "评级",
    "评论日期",
    "评论内容",
    "规范化文本",
    "数据性质",
    "来源记录ID",
)
POLARITY = {1: "差评", 2: "差评", 3: "中评", 4: "好评", 5: "好评"}
REAL_ONLINE = "线上原始"


def clean_text(value: Any) -> str:
    """Normalize display text while preserving the reviewer's wording."""
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    return " ".join(text.strip().split())


def normalized_key(value: str) -> str:
    """Build a comparison key: NFKC, lowercase, no punctuation/space."""
    folded = clean_text(value).lower()
    return "".join(
        ch
        for ch in folded
        if unicodedata.category(ch)[0] not in {"P", "Z", "C"}
    )


def parse_star(value: Any) -> tuple[int | None, bool]:
    """Return (star, valid). Blank is allowed; other non-1..5 values are not."""
    raw = clean_text(value)
    if raw == "":
        return None, True
    try:
        number = float(raw)
    except ValueError:
        return None, False
    if not number.is_integer() or not 1 <= int(number) <= 5:
        return None, False
    return int(number), True


def clean_reviews(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return cleaned rows, rejected rows with reasons, and an audit summary."""
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing_columns:
        raise ValueError("缺少列: " + ", ".join(missing_columns))

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_text: dict[str, int] = {}
    reject_counter: Counter[str] = Counter()

    def reject(row: pd.Series, line_no: int, code: str, detail: str) -> None:
        item = row.to_dict()
        item["源文件行号"] = line_no
        item["原因代码"] = code
        item["原因详情"] = detail
        rejected.append(item)
        reject_counter[code] += 1

    for offset, row in frame.iterrows():
        line_no = int(offset) + 2  # CSV header is line 1
        rid = clean_text(row.get("评论ID"))
        text = clean_text(row.get("评论内容"))
        date_raw = clean_text(row.get("评论日期"))
        provenance = clean_text(row.get("数据性质"))

        absent = [
            name
            for name, value in (
                ("评论ID", rid),
                ("评论内容", text),
                ("评论日期", date_raw),
                ("数据性质", provenance),
            )
            if not value
        ]
        if absent:
            reject(row, line_no, "缺少必填字段", "、".join(absent))
            continue
        if rid in seen_ids:
            reject(row, line_no, "重复评论ID", rid)
            continue

        key = normalized_key(text)
        if key in seen_text:
            reject(
                row,
                line_no,
                "规范化正文重复",
                f"与源文件第 {seen_text[key]} 行规范化后相同",
            )
            continue

        star, valid_star = parse_star(row.get("星级"))
        if not valid_star:
            reject(row, line_no, "星级非法", clean_text(row.get("星级")))
            continue

        stamp = pd.to_datetime(date_raw, errors="coerce", format="mixed")
        if pd.isna(stamp):
            reject(row, line_no, "日期非法", date_raw)
            continue

        seen_ids.add(rid)
        seen_text[key] = line_no
        accepted.append(
            {
                "评论ID": rid,
                "SKU": clean_text(row.get("SKU")),
                "星级": star,
                "评级": POLARITY.get(star, "未标"),
                "评论日期": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                "评论内容": text,
                "规范化文本": key,
                "数据性质": provenance,
                "来源记录ID": clean_text(row.get("来源记录ID")),
            }
        )

    clean = pd.DataFrame(accepted, columns=list(CLEAN_COLUMNS))
    rejected_frame = pd.DataFrame(rejected)
    stars = clean["星级"].dropna().astype(int)
    stamps = pd.to_datetime(clean["评论日期"])
    online = int((clean["数据性质"] == REAL_ONLINE).sum())
    summary: dict[str, Any] = {
        "input_rows": int(len(frame)),
        "accepted_rows": int(len(clean)),
        "rejected_rows": int(len(rejected_frame)),
        "reject_reasons": dict(sorted(reject_counter.items())),
        "quality_checks": {
            "unique_comment_ids": int(clean["评论ID"].nunique()),
            "empty_comment_content": int((clean["评论内容"] == "").sum()),
            "normalized_text_duplicates": int(clean["规范化文本"].duplicated().sum()),
            "missing_star_rows": int(clean["星级"].isna().sum()),
        },
        "star_distribution": {str(k): int(v) for k, v in stars.value_counts().sort_index().items()},
        "polarity_distribution": {
            str(k): int(v) for k, v in clean["评级"].value_counts().sort_index().items()
        },
        "provenance_distribution": {
            str(k): int(v) for k, v in clean["数据性质"].value_counts().sort_index().items()
        },
        "real_online_rows": online,
        "other_or_augmented_rows": int(len(clean) - online),
        "date_range": {
            "min": stamps.min().isoformat(sep=" ") if not stamps.empty else None,
            "max": stamps.max().isoformat(sep=" ") if not stamps.empty else None,
        },
    }
    return clean, rejected_frame, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/sample_reviews.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    clean, rejected, summary = clean_reviews(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output_dir / "clean_reviews.csv", index=False, encoding="utf-8-sig")
    rejected.to_csv(args.output_dir / "rejected_rows.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
