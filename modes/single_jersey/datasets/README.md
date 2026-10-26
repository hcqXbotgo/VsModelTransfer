# Jersey Number Dataset Split

Source: `modes/single_jersey/test`

- `calibration/images`: 5 images per class, using sample indices 000, 004,
  008, 012, and 016.
- `evaluation/images/<label>`: the remaining 15 images per class, organized as
  a standard ImageFolder dataset.
- `calibration/annotations/labels.csv`: maps each flat calibration image to its
  original class-directory name.
- `evaluation/annotations/labels.csv`: maps each ImageFolder-relative path to
  its class-directory name.

The source contains 109 class directories and 20 images per class. Class names
are kept as strings because labels such as `0` and `00` are distinct. The ONNX
model has 111 output logits, so this dataset split does not infer or assign the
two missing model-label mappings.
