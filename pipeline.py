import os

# Đặt trước khi import torch / tensorflow để tránh xung đột OpenMP trên Windows và giảm log thừa
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import base64
import threading
import time
from typing import Dict, Any

import cv2
import joblib
import numpy as np
import tensorflow as tf
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
# from tensorflow import keras
import keras
from ultralytics import SAM

# Cấu hình cấp phát VRAM động để TensorFlow không chiếm hết GPU của PyTorch / MobileSAM
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass

# ==============================================================================
# CẤU HÌNH HẰNG SỐ (KHỚP 100% VỚI NOTEBOOK GỐC)
# ==============================================================================
CLASS_NAMES = ["Chickenpox", "Measles", "Monkeypox", "Normal"]
CLASS_LABELS_VI = {
    "Chickenpox": "Thủy đậu (Chickenpox)",
    "Measles": "Sởi (Measles)",
    "Monkeypox": "Đậu mùa khỉ (Monkeypox)",
    "Normal": "Da bình thường (Normal)",
}
SVM_CLASS_NAMES = CLASS_NAMES
NORMAL_IDX = CLASS_NAMES.index("Normal")
LESION_INDICES = [i for i in range(len(CLASS_NAMES)) if i != NORMAL_IDX]

KERAS_IMG_SIZE = (224, 224)
FEAT_IMG_SIZE = (128, 128)


def _reduce_mean_last(t):
    return tf.reduce_mean(t, axis=-1, keepdims=True)


def _reduce_max_last(t):
    return tf.reduce_max(t, axis=-1, keepdims=True)


def _spatial_attn_output_shape(input_shape):
    return tuple(input_shape[:-1]) + (1,)


_LAMBDA_REPLACEMENTS = {
    "lambda_4": _reduce_mean_last,
    "lambda_5": _reduce_max_last,
    "lambda_6": _reduce_mean_last,
    "lambda_7": _reduce_max_last,
}


def _patch_keras3_lambda() -> None:
    """Thay 4 lớp Lambda của Double CBAM bằng hàm Python thuần (tránh crash bytecode trên Python 3.14)."""
    keras.config.enable_unsafe_deserialization()

    if not hasattr(keras.layers.Lambda, "_orig_from_config"):
        keras.layers.Lambda._orig_from_config = keras.layers.Lambda.from_config
    _orig_from_config = keras.layers.Lambda._orig_from_config

    @classmethod
    def _safe_from_config(cls, config, *args, **kwargs):
        layer_name = config.get("name")
        if layer_name in _LAMBDA_REPLACEMENTS:
            dtype_cfg = config.get("dtype", "float32")
            if isinstance(dtype_cfg, dict) and "config" in dtype_cfg:
                dtype_cfg = dtype_cfg["config"].get("name", "float32")
            return cls(
                function=_LAMBDA_REPLACEMENTS[layer_name],
                output_shape=_spatial_attn_output_shape,
                name=layer_name,
                trainable=config.get("trainable", False),
                dtype=dtype_cfg,
            )
        return _orig_from_config(config, *args, **kwargs)

    keras.layers.Lambda.from_config = _safe_from_config

def _encode_png_data_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Không thể mã hóa ảnh PNG đầu ra.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def get_svm_label_name(raw_label) -> str:
    if isinstance(raw_label, (str, np.str_)):
        return str(raw_label)
    idx = int(raw_label)
    if 0 <= idx < len(SVM_CLASS_NAMES):
        return SVM_CLASS_NAMES[idx]
    return f"Class_{idx}"


class SkinDiagnosisPipeline:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.lock = threading.Lock()

        keras_path = os.path.join(models_dir, "best_skin_model.keras")
        sam_path = os.path.join(models_dir, "mobile_sam.pt")
        scaler_path = os.path.join(models_dir, "scaler.pkl")
        pca_path = os.path.join(models_dir, "pca.pkl")
        svm_path = os.path.join(models_dir, "svm_model.pkl")

        required_files = [
            keras_path,
            sam_path,
            scaler_path,
            pca_path,
            svm_path,
        ]
        missing = [os.path.basename(p) for p in required_files if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(
                f"Thiếu file mô hình trong thư mục '{models_dir}': {', '.join(missing)}"
            )

        # 1. Nạp best_skin_model.keras + tạo grad_model
        print("Đang nạp best_skin_model.keras...")
        _patch_keras3_lambda()
        self.keras_model = keras.models.load_model(keras_path, compile=False, safe_mode=False)

        try:
            target_layer = self.keras_model.get_layer("gradcam_target_out")
            self.gradcam_layer_name = "gradcam_target_out"
            print("✅ Lớp Grad-CAM: gradcam_target_out")
        except ValueError:
            target_layer = next(
                l for l in reversed(self.keras_model.layers) if isinstance(l, keras.layers.Conv2D)
            )
            self.gradcam_layer_name = target_layer.name
            print(f"✅ Lớp Grad-CAM (fallback): {self.gradcam_layer_name}")

        self.grad_model = keras.Model(
            inputs=self.keras_model.inputs,
            outputs=[target_layer.output, self.keras_model.output],
        )

        # 2. Nạp MobileSAM từ thư mục models/
        print("Đang nạp MobileSAM...")
        self.has_cuda = torch.cuda.is_available()
        self.sam_device = 0 if self.has_cuda else "cpu"
        self.mobile_sam = SAM(sam_path)

        # 3. Nạp PyTorch ResNet50 (Deep Features)
        print("Đang nạp PyTorch ResNet50 (Deep Features)...")
        self.device = torch.device("cuda" if self.has_cuda else "cpu")
        resnet_full = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.resnet = torch.nn.Sequential(*(list(resnet_full.children())[:-1])).to(self.device)
        self.resnet.eval()

        self.pt_preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        # 4. Nạp bộ Scaler -> PCA -> SVM
        print("Đang nạp scaler.pkl, pca.pkl, svm_model.pkl...")
        self.scaler = joblib.load(scaler_path)
        self.pca = joblib.load(pca_path)
        self.svm_model = joblib.load(svm_path)

        self.expected_features = int(self.scaler.n_features_in_)
        self.pca_components = int(self.pca.n_components_)
        self.svm_classes = [get_svm_label_name(c) for c in self.svm_model.classes_]

        print("✅ Nạp toàn bộ mô hình thành công!")
        print(f"   - Thiết bị PyTorch/SAM : {self.device}")
        print(f"   - Scaler yêu cầu       : {self.expected_features} chiều")
        print(f"   - Sau PCA              : {self.pca_components} chiều")
        print(f"   - SVM classes          : {self.svm_classes}")

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "status": "ready",
            "device": str(self.device),
            "gradcam_layer": self.gradcam_layer_name,
            "expected_features": self.expected_features,
            "pca_components": self.pca_components,
            "classes": self.svm_classes,
            "class_labels_vi": CLASS_LABELS_VI,
            "has_predict_proba": hasattr(self.svm_model, "predict_proba"),
        }

    # --------------------------------------------------------------------------
    # BƯỚC 1: HYBRID GRAD-CAM + LỌC DA + CIE LAB + MOBILESAM
    # --------------------------------------------------------------------------
    def _compute_gradcam_explanation(self, img_rgb: np.ndarray):
        img_tensor = tf.expand_dims(tf.cast(img_rgb, tf.float32), axis=0)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_tensor, training=False)
            if isinstance(conv_outputs, (list, tuple)):
                conv_outputs = conv_outputs[0]
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]

            preds_np = predictions[0].numpy()
            pred_idx = int(np.argmax(preds_np))
            lesion_prob = float(1.0 - preds_np[NORMAL_IDX])

            target_idx = (
                pred_idx
                if pred_idx != NORMAL_IDX
                else int(LESION_INDICES[np.argmax([preds_np[i] for i in LESION_INDICES])])
            )
            class_channel = predictions[:, target_idx]

        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            heatmap_resized = np.zeros((img_rgb.shape[0], img_rgb.shape[1]), dtype=np.float32)
        else:
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_out_0 = conv_outputs[0]
            heatmap = conv_out_0 @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
            heatmap_resized = cv2.resize(heatmap.numpy(), (img_rgb.shape[1], img_rgb.shape[0]))
        return heatmap_resized, pred_idx, lesion_prob, preds_np

    @staticmethod
    def _get_interior_skin_mask(img_rgb: np.ndarray, L_chan: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        mask_ycrcb = cv2.inRange(ycrcb, np.array([50, 133, 77]), np.array([255, 175, 128])) > 0
        h_chan, s_chan, _ = cv2.split(hsv)
        mask_hsv = ((h_chan <= 25) | (h_chan >= 165)) & (s_chan >= 18) & (s_chan <= 175)
        raw_skin = mask_ycrcb & mask_hsv

        if np.any(raw_skin):
            skin_L_median = float(np.median(L_chan[raw_skin]))
            not_hair_or_shadow = (L_chan >= (skin_L_median - 18.0)) & (L_chan >= 65.0)
            skin_mask = (raw_skin & not_hair_or_shadow).astype(np.uint8) * 255
        else:
            skin_mask = raw_skin.astype(np.uint8) * 255

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, k_open)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, k_close)
        skin_mask = cv2.erode(skin_mask, k_erode, iterations=1)
        return (skin_mask > 0).astype(np.float32)

    def _detect_lesion_spots_with_gradcam(
        self, img_rgb: np.ndarray, heatmap: np.ndarray, is_measles: bool
    ) -> np.ndarray:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        L_chan, a_chan, _ = cv2.split(lab)

        a_bg_fine = cv2.GaussianBlur(a_chan, (17, 17), 0)
        a_bg_wide = cv2.GaussianBlur(a_chan, (35, 35), 0)
        L_bg_fine = cv2.GaussianBlur(L_chan, (19, 19), 0)

        redness_fine = np.maximum(0.0, a_chan - a_bg_fine)
        redness_wide = np.maximum(0.0, a_chan - a_bg_wide)
        darkness_diff = np.maximum(0.0, L_bg_fine - L_chan)
        bright_diff = np.maximum(0.0, L_chan - L_bg_fine)

        if is_measles:
            local_lesion_score = 1.6 * redness_wide + 1.5 * redness_fine + 0.20 * darkness_diff
            soft_cam_weight = 0.55 + 0.45 * heatmap
        else:
            local_lesion_score = (
                1.9 * redness_fine
                + 0.2 * redness_wide
                + 0.15 * darkness_diff
                + 0.65 * bright_diff
            )
            soft_cam_weight = 0.60 + 0.40 * heatmap

        interior_skin = self._get_interior_skin_mask(img_rgb, L_chan)
        return local_lesion_score * interior_skin * soft_cam_weight

    def _detect_lesions_with_keras(
        self, img_bgr: np.ndarray, overlay_color_rgb=(255, 40, 40), alpha=0.4, max_prompts=25
    ):
        h_orig, w_orig = img_bgr.shape[:2]
        img_rgb_224 = cv2.cvtColor(cv2.resize(img_bgr, KERAS_IMG_SIZE), cv2.COLOR_BGR2RGB)
        h_img, w_img = img_rgb_224.shape[:2]

        heatmap, pred_idx, lesion_prob, keras_preds_np = self._compute_gradcam_explanation(
            img_rgb_224
        )
        binary_mask_224 = np.zeros((h_img, w_img), dtype=np.uint8)
        branch_used = "normal_skip"
        sam_prompts_count = 0

        if lesion_prob >= 0.50 and pred_idx != NORMAL_IDX:
            pred_name = CLASS_NAMES[pred_idx].lower()
            is_measles = "measles" in pred_name

            spot_score_map = self._detect_lesion_spots_with_gradcam(
                img_rgb_224, heatmap, is_measles=is_measles
            )
            valid_scores = spot_score_map[spot_score_map > 0]

            if valid_scores.size > 0:
                # NHÁNH 1: Measles (ban phẳng -> CIE Lab + Grad-CAM)
                if is_measles:
                    branch_used = "measles_cielab"
                    ref_score = float(np.percentile(valid_scores, 96.0))
                    thresh = max(ref_score * 0.28, 2.0) * 0.92
                    raw_mask = (spot_score_map >= thresh).astype(np.uint8) * 255

                    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close)
                    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, k_open)

                    num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(clean_mask)
                    for lbl in range(1, num_labels):
                        if 8 <= stats[lbl, cv2.CC_STAT_AREA] <= 2500:
                            binary_mask_224[labels_im == lbl] = 255

                # NHÁNH 2: Chickenpox & Monkeypox (nốt rời -> đa bbox vào MobileSAM)
                else:
                    branch_used = "mobilesam_bbox"
                    ref_score = float(np.percentile(valid_scores, 98.5))
                    seed_thresh = max(ref_score * 0.38, 3.5)

                    seed_mask = (spot_score_map >= seed_thresh).astype(np.uint8) * 255
                    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    seed_mask = cv2.morphologyEx(seed_mask, cv2.MORPH_OPEN, k_open)

                    num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(seed_mask)
                    candidates = []
                    pad = 3

                    for lbl in range(1, num_labels):
                        area = stats[lbl, cv2.CC_STAT_AREA]
                        if area < 6 or area > 350:
                            continue
                        x, y, w, h = (
                            stats[lbl, cv2.CC_STAT_LEFT],
                            stats[lbl, cv2.CC_STAT_TOP],
                            stats[lbl, cv2.CC_STAT_WIDTH],
                            stats[lbl, cv2.CC_STAT_HEIGHT],
                        )
                        mean_score = float(np.mean(spot_score_map[labels_im == lbl]))
                        x1, y1 = max(0, x - pad), max(0, y - pad)
                        x2, y2 = min(w_img - 1, x + w + pad), min(h_img - 1, y + h + pad)
                        candidates.append((mean_score, [x1, y1, x2, y2]))

                    candidates.sort(key=lambda item: item[0], reverse=True)
                    bboxes = [c[1] for c in candidates[:max_prompts]]
                    sam_prompts_count = len(bboxes)

                    if len(bboxes) > 0:
                        img_bgr_224 = cv2.cvtColor(img_rgb_224, cv2.COLOR_RGB2BGR)
                        results = self.mobile_sam.predict(
                            img_bgr_224,
                            bboxes=bboxes,
                            device=self.sam_device,
                            verbose=False,
                        )

                        if results and results[0].masks is not None:
                            sam_masks = results[0].masks.data.cpu().numpy()
                            lab_L = cv2.cvtColor(img_rgb_224, cv2.COLOR_RGB2LAB)[:, :, 0].astype(
                                np.float32
                            )
                            interior_skin = self._get_interior_skin_mask(img_rgb_224, lab_L) > 0

                            for idx, m in enumerate(sam_masks):
                                m_bin = m > 0.5
                                if m_bin.shape != (h_img, w_img):
                                    m_bin = (
                                        cv2.resize(
                                            m_bin.astype(np.uint8),
                                            (w_img, h_img),
                                            interpolation=cv2.INTER_NEAREST,
                                        )
                                        > 0
                                    )

                                m_clean = m_bin & interior_skin
                                area = int(np.sum(m_clean))

                                x1, y1, x2, y2 = bboxes[idx]
                                box_area = max(1, (x2 - x1) * (y2 - y1))

                                if 8 <= area <= 450 and area <= box_area * 1.8:
                                    binary_mask_224[m_clean] = 255
            else:
                branch_used = "no_valid_skin_scores"

        # Resize mask về kích thước ảnh gốc
        mask_binary = cv2.resize(binary_mask_224, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        _, mask_binary = cv2.threshold(mask_binary, 127, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Ảnh đổi màu (tô đỏ bên trong + viền vàng bên ngoài)
        img_doi_mau = img_bgr.copy()
        lesion_pixels = mask_binary == 255
        if np.any(lesion_pixels):
            color_bgr = np.array(overlay_color_rgb[::-1], dtype=np.float32)
            img_doi_mau[lesion_pixels] = (
                (1.0 - alpha) * img_bgr[lesion_pixels].astype(np.float32) + alpha * color_bgr
            ).astype(np.uint8)
        cv2.drawContours(img_doi_mau, contours, -1, (0, 255, 255), thickness=2)

        # Ảnh khoanh viền (viền xanh lá + bounding box cam)
        img_khoanh_vien = img_bgr.copy()
        cv2.drawContours(img_khoanh_vien, contours, -1, (0, 255, 0), thickness=2)
        for cnt in contours:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            cv2.rectangle(img_khoanh_vien, (x, y), (x + w_box, y + h_box), (0, 140, 255), 1)

        # Ảnh trực quan bổ sung: Grad-CAM Heatmap phủ lên ảnh gốc
        heatmap_orig = cv2.resize(heatmap, (w_orig, h_orig))
        heatmap_u8 = np.uint8(np.clip(heatmap_orig, 0.0, 1.0) * 255)
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        img_gradcam = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)

        meta = {
            "keras_pred_label": CLASS_NAMES[pred_idx],
            "lesion_prob": lesion_prob,
            "keras_probs": [
                {"label": CLASS_NAMES[i], "label_vi": CLASS_LABELS_VI[CLASS_NAMES[i]], "prob": float(keras_preds_np[i] * 100.0)}
                for i in range(len(CLASS_NAMES))
            ],
            "branch_used": branch_used,
            "sam_prompts_count": sam_prompts_count,
            "num_lesions_orig": len(contours),
            "area_ratio_orig_pct": float(np.count_nonzero(mask_binary) / max(1, h_orig * w_orig) * 100.0),
        }

        return img_doi_mau, img_khoanh_vien, mask_binary, img_gradcam, meta

    # --------------------------------------------------------------------------
    # BƯỚC 2: TRÍCH XUẤT ĐÚNG 4343 ĐẶC TRƯNG
    # --------------------------------------------------------------------------
    @staticmethod
    def _extract_color_histogram(img_doi_mau, mask, bins=(8, 8, 8)):
        hsv = cv2.cvtColor(img_doi_mau, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], mask, bins, [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    @staticmethod
    def _extract_glcm(img_doi_mau, mask):
        masked_img = cv2.bitwise_and(img_doi_mau, img_doi_mau, mask=mask)
        gray = cv2.cvtColor(masked_img, cv2.COLOR_BGR2GRAY)
        glcm = graycomatrix(
            gray,
            distances=[1],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=256,
            symmetric=True,
            normed=True,
        )
        props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
        features = [graycoprops(glcm, prop).mean() for prop in props]
        return np.nan_to_num(np.array(features, dtype=np.float32), nan=0.0)

    @staticmethod
    def _extract_lbp(img_doi_mau, mask, P=8, R=1):
        masked_img = cv2.bitwise_and(img_doi_mau, img_doi_mau, mask=mask)
        gray = cv2.cvtColor(masked_img, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        n_bins = P + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        return np.nan_to_num(hist.astype(np.float32), nan=0.0)

    @staticmethod
    def _extract_hog(img_khoanh_vien):
        gray = cv2.cvtColor(img_khoanh_vien, cv2.COLOR_BGR2GRAY)
        return hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )

    @staticmethod
    def _extract_mask_morphology(mask):
        total_area = mask.shape[0] * mask.shape[1]
        lesion_area = np.count_nonzero(mask)
        area_ratio = lesion_area / total_area
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        num_lesions = len(contours)
        max_perimeter = max([cv2.arcLength(c, True) for c in contours], default=0.0)
        return np.array([area_ratio, num_lesions, max_perimeter], dtype=np.float32)

    def _extract_deep_features(self, img_doi_mau, mask):
        masked_img = cv2.bitwise_and(img_doi_mau, img_doi_mau, mask=mask)
        img_rgb = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        input_tensor = self.pt_preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.resnet(input_tensor)
        return features.squeeze().cpu().numpy()

    def _extract_4343_features(self, img_doi_mau, img_khoanh_vien, mask_binary):
        dm_128 = cv2.resize(img_doi_mau, FEAT_IMG_SIZE)
        kv_128 = cv2.resize(img_khoanh_vien, FEAT_IMG_SIZE)
        m_128 = cv2.resize(mask_binary, FEAT_IMG_SIZE, interpolation=cv2.INTER_NEAREST)
        _, m_128 = cv2.threshold(m_128, 127, 255, cv2.THRESH_BINARY)

        feats = np.concatenate(
            [
                self._extract_color_histogram(dm_128, m_128),  # 512
                self._extract_glcm(dm_128, m_128),             # 6
                self._extract_lbp(dm_128, m_128),              # 10
                self._extract_hog(kv_128),                     # 1764
                self._extract_mask_morphology(m_128),          # 3
                self._extract_deep_features(dm_128, m_128),    # 2048
            ]
        )
        return feats.reshape(1, -1)

    # --------------------------------------------------------------------------
    # HÀM CHẨN ĐOÁN CHÍNH (THREAD-SAFE)
    # --------------------------------------------------------------------------
    def predict(self, img_bgr: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self.lock:
            img_doi_mau, img_khoanh_vien, mask_binary, img_gradcam, hybrid_meta = (
                self._detect_lesions_with_keras(img_bgr)
            )
            features = self._extract_4343_features(img_doi_mau, img_khoanh_vien, mask_binary)
            features_scaled = self.scaler.transform(features)
            features_pca = self.pca.transform(features_scaled)

            svm_probs_list = []
            if hasattr(self.svm_model, "predict_proba"):
                probs = self.svm_model.predict_proba(features_pca)[0]
                best_pos = int(np.argmax(probs))
                svm_label = get_svm_label_name(self.svm_model.classes_[best_pos])
                confidence = float(probs[best_pos] * 100.0)
                for raw_cls, p in zip(self.svm_model.classes_, probs):
                    cls_name = get_svm_label_name(raw_cls)
                    svm_probs_list.append(
                        {
                            "label": cls_name,
                            "label_vi": CLASS_LABELS_VI.get(cls_name, cls_name),
                            "prob": float(p * 100.0),
                        }
                    )
            else:
                pred_raw = self.svm_model.predict(features_pca)[0]
                svm_label = get_svm_label_name(pred_raw)
                confidence = None

        elapsed_sec = round(time.perf_counter() - t0, 2)
        h_orig, w_orig = img_bgr.shape[:2]

        return {
            "prediction": svm_label,
            "prediction_vi": CLASS_LABELS_VI.get(svm_label, svm_label),
            "confidence": confidence,
            "probabilities": svm_probs_list,
            "elapsed_sec": elapsed_sec,
            "image_size": f"{w_orig} × {h_orig}",
            "feature_dim": int(features.shape[1]),
            "pca_dim": int(features_pca.shape[1]),
            "device": str(self.device),
            "hybrid": hybrid_meta,
            "images": {
                "original": _encode_png_data_url(img_bgr),
                "recolored": _encode_png_data_url(img_doi_mau),
                "contoured": _encode_png_data_url(img_khoanh_vien),
                "mask": _encode_png_data_url(mask_binary),
                "gradcam": _encode_png_data_url(img_gradcam),
            },
        }