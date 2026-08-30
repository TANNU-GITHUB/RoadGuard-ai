from scripts.evaluate import anpr_metrics, detection_metrics, event_metrics


def test_detection_metrics_perfect_match():
    gt = [{"image_id": 1, "bbox": [0, 0, 10, 10], "class": "car", "confidence": 0.9}]
    pred = [{"image_id": 1, "bbox": [0, 0, 10, 10], "class": "car", "confidence": 0.9}]
    m = detection_metrics(gt, pred)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["kind"] == "model_detection"


def test_anpr_metrics():
    gt = [{"id": "1", "plate": "DL01AB1234"}]
    pred = [{"id": "1", "plate": "DL01AB1234"}]
    m = anpr_metrics(gt, pred)
    assert m["exact_plate_accuracy"] == 1.0


def test_event_metrics_fp_rate():
    gt = [{"event_type": "WRONG_WAY", "track_id": 1, "camera_id": "CAM01"}]
    pred = [
        {"event_type": "WRONG_WAY", "track_id": 1, "camera_id": "CAM01", "pipeline_status": "CONFIRMED"},
        {"event_type": "WRONG_WAY", "track_id": 2, "camera_id": "CAM01", "pipeline_status": "CONFIRMED"},
    ]
    m = event_metrics(gt, pred)
    assert m["kind"] == "system_event"
    assert m["tp"] == 1
    assert m["fp"] == 1
