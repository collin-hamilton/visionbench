import unittest

from visionbench.evaluation import evaluate, image_metrics, text_similarity
from visionbench.image import GrayImage


class EvaluationTests(unittest.TestCase):
    def test_text_similarity_normalizes_case_and_space(self) -> None:
        self.assertEqual(1.0, text_similarity(" lot  123 ", "LOT 123"))
        self.assertLess(text_similarity("LOT 123", "LOT 128"), 1.0)

    def test_sharp_edges_score_above_flat_image(self) -> None:
        flat = GrayImage(8, 8, (128,) * 64)
        checker = GrayImage(8, 8, tuple(40 if (x + y) % 2 else 210 for y in range(8) for x in range(8)))
        self.assertGreater(image_metrics(checker)["sharpness"], image_metrics(flat)["sharpness"])
        self.assertGreater(
            evaluate("checker", checker, "LOT 123", "LOT 123").quality_score,
            evaluate("flat", flat, "LOT 123", "LOT 123").quality_score,
        )

    def test_crop_uses_requested_roi(self) -> None:
        image = GrayImage(4, 3, tuple(range(12)), 20)
        crop = image.crop(1, 1, 2, 2)
        self.assertEqual((5, 6, 9, 10), crop.pixels)

    def test_invalid_roi_is_rejected(self) -> None:
        image = GrayImage(2, 2, (0, 1, 2, 3), 3)
        with self.assertRaises(ValueError):
            image.crop(1, 1, 2, 2)


if __name__ == "__main__":
    unittest.main()

