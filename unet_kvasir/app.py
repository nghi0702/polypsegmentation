
from pathlib import Path

import numpy as np
import torch
import streamlit as st
import segmentation_models_pytorch as smp
from PIL import Image
from torchvision import transforms

# Đường dẫn thư mục chứa app.py
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS = BASE_DIR / "step1_unet.pth"

IMG_SIZE = (128, 128)

tf = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

st.title("Phân đoạn polyp bằng U-Net")
st.caption("Mô hình học tập, không dùng để chẩn đoán y tế.")

@st.cache_resource
def load_model():
    # Kiểm tra file trọng số
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số: {WEIGHTS}"
        )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=2
    )

    state_dict = torch.load(
        WEIGHTS,
        map_location="cpu",
        weights_only=True
    )

    # Nạp trọng số
    model.load_state_dict(state_dict)
    model.eval()

    return model


def predict(model, image):
    x = tf(image).unsqueeze(0)

    with torch.no_grad():
        mask = (
            model(x)
            .argmax(1)
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

    mask_img = Image.fromarray(mask * 255).resize(
        image.size,
        Image.Resampling.NEAREST
    )

    return np.array(mask_img) > 0


def calculate_metrics(pred_mask, true_mask):
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)

    TP = np.logical_and(pred, true).sum()
    TN = np.logical_and(~pred, ~true).sum()
    FP = np.logical_and(pred, ~true).sum()
    FN = np.logical_and(~pred, true).sum()

    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-8)
    dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)
    iou = TP / (TP + FP + FN + 1e-8)

    return accuracy * 100, dice * 100, iou * 100


def overlay(image, mask, alpha=0.5):
    img = np.array(image).astype(np.float32)
    img[mask] = (
        img[mask] * (1 - alpha)
        + np.array([255, 0, 0], dtype=np.float32) * alpha
    )
    return img.astype(np.uint8)


file = st.file_uploader(
    "Chọn ảnh nội soi",
    type=["jpg", "jpeg", "png"]
)

if file is not None:
    image = Image.open(file).convert("RGB")

    try:
        if file:
            image = Image.open(file).convert("RGB")
            mask = predict(load_model(), image)

            c1, c2, c3 = st.columns(3)

            c1.image(image, caption="Ảnh gốc", use_container_width=True)
            c2.image(mask.astype(np.uint8) * 255, caption="Mask dự đoán", use_container_width=True)
            c3.image(overlay(image, mask), caption="Chồng lên ảnh gốc", use_container_width=True)

            st.write(
                f"Vùng polyp dự đoán chiếm khoảng {mask.mean() * 100:.1f}% diện tích ảnh."
            )

            st.subheader("Đánh giá kết quả mô hình")

            true_file = st.file_uploader(
                "Chọn mask Ground Truth tương ứng",
                type=["png", "jpg", "jpeg"]
            )

            if true_file:
                true_mask = Image.open(true_file).convert("L")
                true_mask = true_mask.resize(image.size, Image.NEAREST)
                true_mask = np.array(true_mask) > 127

                accuracy, dice, iou = calculate_metrics(mask, true_mask)

                col1, col2, col3 = st.columns(3)

                col1.metric("Accuracy", f"{accuracy:.2f}%")
                col2.metric("Dice Score", f"{dice:.2f}%")
                col3.metric("IoU", f"{iou:.2f}%")

    except Exception as e:
        st.error(f"Lỗi khi tải hoặc dự đoán mô hình: {e}")