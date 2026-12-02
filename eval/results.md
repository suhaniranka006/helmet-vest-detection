# Ground-truth evaluation

39 hand-labelled images (assign_mode=region). People are compared by COUNT per image (not matched one to one), so these are approximate.

## imgsz 640, person conf 0.4

| Metric | Value |
|---|---|
| images | 39 |
| true_people | 103 |
| pred_people | 94 |
| people_recall | 0.84 |
| extra_people | 7 |
| unsafe_image_tp | 22 |
| unsafe_image_fp | 2 |
| unsafe_image_fn | 2 |
| unsafe_image_tn | 13 |
| unsafe_image_precision | 0.92 |
| unsafe_image_recall | 0.92 |
| image_accuracy | 0.90 |
| pred_safe_people | 14 |
| false_safe_people | 0 |
| false_safe_rate | 0.00 |
| clean_images | 11 |
| clean_images_wrongly_flagged | 2 |

## imgsz 1280, person conf 0.2

| Metric | Value |
|---|---|
| images | 39 |
| true_people | 103 |
| pred_people | 132 |
| people_recall | 0.98 |
| extra_people | 31 |
| unsafe_image_tp | 22 |
| unsafe_image_fp | 4 |
| unsafe_image_fn | 2 |
| unsafe_image_tn | 11 |
| unsafe_image_precision | 0.85 |
| unsafe_image_recall | 0.92 |
| image_accuracy | 0.85 |
| pred_safe_people | 13 |
| false_safe_people | 1 |
| false_safe_rate | 0.08 |
| clean_images | 11 |
| clean_images_wrongly_flagged | 4 |
