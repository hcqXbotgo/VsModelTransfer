# Single Pose Dataset Split

Source: `modes/single_pose/test_v6_select_single_for_rknn_withlabels`

- `calibration/images`: 20 calibration images.
- `evaluation/images`: 80 evaluation images.
- `evaluation/annotations/instances.json`: COCO Keypoints annotations for the
  80 evaluation images.

The split is deterministic: source images are ordered by their SHA-256 content
hash, the first 20 image-label pairs form the calibration set, and the
remaining 80 pairs form the evaluation set. Each annotation row contains a
class, one normalized bounding box, and 21 normalized keypoints with visibility
values (68 fields total).

The COCO category order matches the model output: `none`, `ok`, `palm`, and
`peace`, with contiguous category IDs 1 through 4. Each annotation contains a
pixel-space bounding box and the MediaPipe-style 21 hand keypoints. Calibration
does not require annotations, and all original YOLO Pose TXT files remain in
the source dataset.

The current evaluation pipeline does not yet implement Pose metrics. A future
COCO OKS evaluator must configure 21 keypoint sigmas instead of pycocotools'
default 17-person-keypoint sigmas.
