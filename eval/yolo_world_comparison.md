# Fine-tuned YOLOv8n vs Zero-shot YOLO-World

Evaluated on 39 hand-labelled images (imgsz=640, assign_mode=region).

| Metric | Fine-tuned YOLOv8n | Zero-shot YOLO-World |
|---|---|---|
| images | 39 | 39 |
| true_people | 103 | 103 |
| pred_people | 94 | 94 |
| people_recall | 0.84 | 0.84 |
| extra_people | 7 | 7 |
| unsafe_image_tp | 22 | 24 |
| unsafe_image_fp | 2 | 9 |
| unsafe_image_fn | 2 | 0 |
| unsafe_image_tn | 13 | 6 |
| unsafe_image_precision | 0.92 | 0.73 |
| unsafe_image_recall | 0.92 | 1.00 |
| image_accuracy | 0.90 | 0.77 |
| pred_safe_people | 14 | 0 |
| false_safe_people | 0 | 0 |
| false_safe_rate | 0.00 | n/a |
| clean_images | 11 | 11 |
| clean_images_wrongly_flagged | 2 | 9 |
| avg_ms_per_image | 95.90 | 140.70 |
