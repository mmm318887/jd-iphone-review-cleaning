from pathlib import Path
import unittest

import pandas as pd

from src.clean_reviews import clean_reviews

ROOT = Path(__file__).resolve().parents[1]


class CleanReviewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(
            ROOT / "data" / "sample_reviews.csv",
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
        cls.clean, cls.rejected, cls.summary = clean_reviews(cls.raw)

    def test_sample_counts_and_reject_reasons(self) -> None:
        self.assertEqual(len(self.raw), 27)
        self.assertEqual(self.summary["accepted_rows"], 20)
        self.assertEqual(self.summary["rejected_rows"], 7)
        self.assertEqual(
            self.summary["reject_reasons"],
            {
                "重复评论ID": 1,
                "规范化正文重复": 1,
                "缺少必填字段": 3,
                "星级非法": 1,
                "日期非法": 1,
            },
        )

    def test_clean_output_quality_checks(self) -> None:
        self.assertEqual(len(self.clean), 20)
        self.assertEqual(
            self.summary["quality_checks"],
            {
                "unique_comment_ids": 20,
                "empty_comment_content": 0,
                "normalized_text_duplicates": 0,
                "missing_star_rows": 1,
            },
        )
        self.assertEqual(self.clean["评级"].value_counts().to_dict()["未标"], 1)

    def test_distributions_keep_unknown_stars_and_provenance(self) -> None:
        self.assertEqual(
            self.summary["star_distribution"],
            {"1": 2, "2": 2, "3": 3, "4": 4, "5": 8},
        )
        self.assertEqual(
            self.summary["polarity_distribution"],
            {"中评": 3, "好评": 12, "差评": 4, "未标": 1},
        )
        self.assertEqual(
            self.summary["provenance_distribution"],
            {"同义改写": 2, "文档并入": 2, "程序合成": 5, "线上原始": 11},
        )
        self.assertEqual(self.summary["real_online_rows"], 11)
        self.assertEqual(self.summary["other_or_augmented_rows"], 9)

    def test_known_rejected_examples(self) -> None:
        by_id = {str(row["评论ID"]): row for _, row in self.rejected.iterrows()}
        self.assertEqual(by_id["DEMO-003"]["原因代码"], "重复评论ID")
        self.assertEqual(by_id["DEMO-012"]["原因代码"], "规范化正文重复")
        self.assertEqual(by_id["DEMO-E03"]["原因代码"], "星级非法")
        self.assertEqual(by_id["DEMO-E04"]["原因代码"], "日期非法")
        self.assertEqual(by_id["DEMO-E05"]["原因代码"], "缺少必填字段")

    def test_second_pass_is_stable(self) -> None:
        clean_again, rejected_again, _ = clean_reviews(self.clean.copy())
        self.assertEqual(len(rejected_again), 0)
        self.assertEqual(len(clean_again), 20)
        self.assertEqual(clean_again["评论ID"].tolist(), self.clean["评论ID"].tolist())

    def test_missing_column_is_explicit(self) -> None:
        with self.assertRaisesRegex(ValueError, "缺少列"):
            clean_reviews(self.raw.drop(columns=["数据性质"]))


if __name__ == "__main__":
    unittest.main()
