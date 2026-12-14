"""HAM10000 skin-lesion demo (Streamlit).

Model: ResNet-18 fine-tuned on HAM10000, 7 classes, 224x224, ImageNet normalisation.
The checkpoint is a plain state_dict saved by the training notebook
(torch.save(ft.state_dict(), "outputs/final_model.pt")).

Inference mirrors the notebook exactly:
  centre-square crop -> area-average resize to 224 -> /255 -> ImageNet mean/std
  -> 8-view dihedral TTA, averaged in probability space.
"""

import json
import os

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

IMG_SIZE = 224
CKPT = "final_model.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# operating point chosen on the validation set for melanoma recall >= 0.90
MEL_THRESHOLD = 0.123
MEL_INDEX = 5

AR = {
    "actinic_keratoses": "التقران السفعي",
    "basal_cell_carcinoma": "سرطان الخلايا القاعدية",
    "benign_keratosis-like_lesions": "آفات حميدة شبيهة بالتقران",
    "dermatofibroma": "الورم الليفي الجلدي",
    "melanocytic_Nevi": "وحمة ميلانينية",
    "melanoma": "الميلانوما",
    "vascular_lesions": "آفات وعائية",
}
SHORT = {
    "actinic_keratoses": "akiec",
    "basal_cell_carcinoma": "bcc",
    "benign_keratosis-like_lesions": "bkl",
    "dermatofibroma": "df",
    "melanocytic_Nevi": "nv",
    "melanoma": "mel",
    "vascular_lesions": "vasc",
}


def build_model(n_classes):
    """ResNet-18 with a fresh 7-way head. ImageNet weights are not downloaded:
    every weight comes from the checkpoint."""
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def load_checkpoint(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        obj.eval()
        return obj, "الملف محفوظ كموديل كامل."

    state = obj
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError("final_model.pt ليس state_dict ولا موديل محفوظ.")

    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}

    n_classes = 7
    for key in ("fc.weight", "classifier.2.weight"):
        if key in state:
            n_classes = int(state[key].shape[0])
            break

    model = build_model(n_classes)
    note = "الملف محفوظ كـstate_dict واتحمّل بالكامل."
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        model.load_state_dict(state, strict=False)
        note = "اتحمّل مع تجاهل مفاتيح مش متطابقة: " + str(exc).splitlines()[0]
    model.eval()
    return model, note


def center_square(arr):
    h, w = arr.shape[:2]
    m = min(h, w)
    y, x = (h - m) // 2, (w - m) // 2
    return arr[y:y + m, x:x + m]


def to_tensor(image):
    arr = center_square(np.asarray(image.convert("RGB")))
    pil = Image.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), Image.BOX)  # BOX = area averaging
    x = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, x):
    r1 = x.rot90(1, (2, 3))
    r3 = x.rot90(3, (2, 3))
    views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3),
             r1, r1.flip(3), r3, r3.flip(3)]
    probs = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
    return probs[0]


st.set_page_config(page_title="Skin Lesion Classifier", page_icon="🔬", layout="centered")


@st.cache_resource(show_spinner="بيحمّل الموديل...")
def get_model():
    with open("classes.json", encoding="utf-8") as f:
        classes = json.load(f)
    model, note = load_checkpoint(CKPT)
    return model, classes, note


st.title("تصنيف آفات الجلد · Skin Lesion Classifier")
st.caption("HAM10000")

st.info(
    "ارفع صورة dermoscopy لآفة جلدية.\n"
    "Upload a dermoscopy image of a skin lesion.\n\n"
    "أي صورة تانية الموديل هيختار لها أقرب فئة من السبعة، والنتيجة مالهاش معنى.\n"
    "Any other image still gets one of the seven classes, and that result means nothing."
)

if not os.path.exists(CKPT):
    st.error(
        "ملف final_model.pt مش موجود في الريبو. حمّله من outputs جوا الكولاب "
        "وحطه جنب app.py في نفس الفولدر."
    )
    st.stop()

model, classes, load_note = get_model()

uploaded = st.file_uploader("ارفع صورة الآفة · Upload a lesion image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="الصورة المرفوعة · Uploaded image", use_container_width=True)

    probs = predict(model, to_tensor(image))
    order = torch.argsort(probs, descending=True)
    top = int(order[0])

    with col2:
        st.metric("التصنيف المتوقع · Predicted class", AR.get(classes[top], classes[top]))
        st.metric("درجة الثقة · Confidence", f"{probs[top].item() * 100:.1f}%")

    st.subheader("الاحتمالات لكل فئة · Probability per class")
    for i in order.tolist():
        st.progress(
            float(probs[i]),
            text=f"{AR.get(classes[i], classes[i])} · {classes[i]} ({SHORT.get(classes[i], '')}) — {probs[i].item() * 100:.1f}%",
        )

    mel_p = float(probs[MEL_INDEX])
    st.divider()
    st.subheader("درجة الموديل للميلانوما · Model melanoma score")
    st.write(f"درجة الموديل للميلانوما في الصورة دي: **{mel_p * 100:.1f}%**  ·  model score, not a diagnosis")
    if mel_p >= MEL_THRESHOLD:
        st.warning(
            f"الدرجة فوق نقطة التشغيل ({MEL_THRESHOLD}) اللي اختارناها على الـvalidation "
            "عشان نمسك 90% من حالات الميلانوما.\n"
            f"Above the operating point ({MEL_THRESHOLD}), chosen on validation for "
            "melanoma recall >= 0.90. A model score, not a diagnosis."
        )
    else:
        st.info(
            f"الدرجة تحت نقطة التشغيل ({MEL_THRESHOLD}). نقطة التشغيل دي بترفع الاستدعاء "
            "وثمنها دقة أقل على الفئات التانية، وكونها تحت العتبة مش معناه إن مفيش حاجة.\n"
            f"Below the operating point ({MEL_THRESHOLD}): a high-recall setting, paid for "
            "with lower precision elsewhere. Being below it does not rule anything out."
        )

    with st.expander("تفاصيل تقنية · Technical details"):
        st.write("- الموديل: ResNet-18 مدرّب على HAM10000، 7 فئات، 224×224، تطبيع ImageNet")
        st.write("- التوقع بمتوسط 8 تحويلات (TTA): الأصل + قلب أفقي ورأسي + دوران 90 و270 درجة")
        st.write(f"- عدد البارامترات: {sum(p.numel() for p in model.parameters()):,}")
        st.write(f"- تحميل الـcheckpoint: {load_note}")
        st.write("- نتايج مجموعة الاختبار: accuracy 0.717 · macro-F1 0.618 (مجال الثقة من 0.57 لـ0.66) · melanoma recall 0.665 عند argmax، و0.921 عند نقطة التشغيل")
