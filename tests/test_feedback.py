import numpy as np

from us_quality.feedback.quality import (
    compute_boundary_entropy,
    compute_contrast_score,
    generate_quality_report,
)


def _confident_probs(
    mask: np.ndarray,
    confidence: float = 0.95,
    num_classes: int = 4,
) -> np.ndarray:
    probs = np.full(
        (num_classes, *mask.shape),
        (1.0 - confidence) / (num_classes - 1),
        dtype=np.float32,
    )
    for class_id in range(num_classes):
        probs[class_id, mask == class_id] = confidence
    return probs


def test_low_contrast_image_triggers_low_contrast_warning() -> None:
    image = np.full((64, 64), 0.5, dtype=np.float32)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:44, 20:44] = 1
    mask[16:22, 24:40] = 3
    probs = _confident_probs(mask)

    report = generate_quality_report(image, probs, mask)

    assert compute_contrast_score(image) == 0.0
    assert any(item.label == "Low contrast" for item in report.items)
    assert report.overall_label == "Review recommended"


def test_uniform_probabilities_trigger_low_confidence_and_high_entropy() -> None:
    image = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:44, 20:44] = 1
    probs = np.full((4, 64, 64), 0.25, dtype=np.float32)

    report = generate_quality_report(image, probs, mask)

    assert report.mean_confidence < 0.50
    assert compute_boundary_entropy(probs, mask) > 0.95
    assert any(item.label == "Low confidence" for item in report.items)
    assert any(item.label == "Uncertain boundary" for item in report.items)
    assert report.overall_label == "Poor/uncertain view"


def test_empty_mask_triggers_area_warning() -> None:
    image = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = np.zeros((64, 64), dtype=np.uint8)
    probs = _confident_probs(mask)

    report = generate_quality_report(image, probs, mask)

    assert report.foreground_area_ratio == 0.0
    assert any(item.label == "Possible poor view quality" for item in report.items)
    assert report.overall_label == "Poor/uncertain view"


def test_normal_confident_synthetic_prediction_returns_high_confidence() -> None:
    image = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[18:46, 24:40] = 2
    mask[22:42, 27:37] = 1
    mask[10:20, 24:40] = 3
    probs = _confident_probs(mask, confidence=0.97)

    report = generate_quality_report(image, probs, mask, inference_ms=12.3)

    assert report.overall_label == "High confidence"
    assert report.mean_confidence > 0.95
    assert report.inference_ms == 12.3
    assert report.class_area_ratios == {
        "lv_cavity": np.mean(mask == 1),
        "lv_myocardium": np.mean(mask == 2),
        "left_atrium": np.mean(mask == 3),
    }


def test_report_to_dict_matches_structured_feedback_shape() -> None:
    image = np.linspace(0, 1, 32 * 32, dtype=np.float32).reshape(32, 32)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:20, 10:18] = 1
    mask[20:26, 10:18] = 2
    mask[4:8, 10:18] = 3
    probs = _confident_probs(mask, confidence=0.80)

    report = generate_quality_report(image, probs, mask, inference_ms=43.7).to_dict()

    assert set(report) >= {
        "overall_label",
        "mean_confidence",
        "contrast_score",
        "boundary_entropy",
        "foreground_area_ratio",
        "class_area_ratios",
        "inference_ms",
        "items",
    }
    assert set(report["class_area_ratios"]) == {"lv_cavity", "lv_myocardium", "left_atrium"}
    assert isinstance(report["items"][0]["label"], str)


def test_confidence_uses_probability_argmax_foreground_not_cleaned_mask() -> None:
    image = np.linspace(0, 1, 16 * 16, dtype=np.float32).reshape(16, 16)
    pred_mask = np.zeros((16, 16), dtype=np.uint8)
    probs = np.zeros((4, 16, 16), dtype=np.float32)
    probs[0] = 0.05
    probs[1] = 0.85
    probs[2] = 0.05
    probs[3] = 0.05

    report = generate_quality_report(image, probs, pred_mask)

    assert np.isclose(report.mean_confidence, 0.85)
    assert any(item.label == "High confidence" for item in report.items)
