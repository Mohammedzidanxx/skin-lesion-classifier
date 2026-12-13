# Skin Lesion Classifier — HAM10000 demo

Streamlit demo for a ResNet-18 fine-tuned on HAM10000 (7 dermoscopic classes).
Upload an image, get the predicted class, the probability of every class, and the
melanoma probability against an operating point chosen on the validation split.

## Files
- `app.py` — the Streamlit app.
- `final_model.pt` — the trained state_dict (ResNet-18, 7-way head), saved from the
  training notebook at `outputs/final_model.pt`.
- `classes.json` — class order used by the head.
- `requirements.txt` — CPU-only torch wheel via the PyTorch extra index.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Numbers from the training notebook (test split, 1,503 images / 1,127 lesions)
- accuracy 0.717
- macro-F1 0.618, bootstrap 95% CI [0.57, 0.66]
- melanoma recall 0.665 at argmax, 0.921 at the operating point (threshold 0.123,
  chosen on validation for recall >= 0.90, specificity 0.621)

## Note
Course project on a public research dataset. Not a medical device and not a
diagnostic tool.
