import torch
import torchxrayvision as xrv
from PIL import Image
import numpy as np

try:
    from torchcam.methods import SmoothGradCAMpp
    TORCHCAM_AVAILABLE = True
except ImportError:
    TORCHCAM_AVAILABLE = False

def _get_bbox_from_heatmap(heatmap, threshold=0.3):
    """热力图 → bbox"""
    h, w = heatmap.shape
    binary = heatmap > threshold
    if not np.any(binary):
        return [w//4, h//4, 3*w//4, 3*h//4]
    coords = np.column_stack(np.where(binary))
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    return [int(x_min), int(y_min), int(x_max), int(y_max)]

def run_visual_grounding(image: Image.Image, finding: str):
    """CAM-based weakly-supervised grounding (独立模型实例)"""
    if not TORCHCAM_AVAILABLE:
        raise RuntimeError("torchcam not installed.")
    
    from models.classifier import MODEL as CLASSIFIER_GLOBAL, CHEXPERT_14_LABELS
    if CLASSIFIER_GLOBAL is None:
        raise RuntimeError("Classifier model not loaded.")
    
    if finding not in CHEXPERT_14_LABELS:
        raise ValueError(f"Finding '{finding}' not in: {CHEXPERT_14_LABELS}")
    
    # 🔹 每次创建独立 DenseNet 模型实例
    classifier_model = xrv.models.DenseNet(weights="densenet121-res224-all")
    classifier_model.eval()
    
    target_layer = "features.norm5"
    cam_extractor = SmoothGradCAMpp(classifier_model, target_layer=target_layer)
    
    # 图片处理
    if image.mode != 'L':
        image = image.convert('L')
    img_np = np.array(image)
    img_norm = xrv.datasets.normalize(img_np, 255)
    img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float()
    img_tensor = torch.nn.functional.interpolate(img_tensor, size=(224, 224), mode='bilinear')
    img_tensor.requires_grad_(True)
    
    # 前向 + CAM
    with torch.enable_grad():
        logits = classifier_model(img_tensor)
        class_idx = CHEXPERT_14_LABELS.index(finding)
        activation_map = cam_extractor(class_idx, logits)
    
    # 🔹 生成 heatmap 并 resize到原图
    heatmap = activation_map[0].squeeze(0).cpu().numpy()
    heatmap_resized = np.array(Image.fromarray(heatmap).resize(image.size, Image.BILINEAR))
    
    bbox = _get_bbox_from_heatmap(heatmap_resized, threshold=0.3)
    
    # 清理 GPU
    del classifier_model, cam_extractor, img_tensor, logits, activation_map
    torch.cuda.empty_cache()
    
    return {
        "type": "bbox",
        "data": bbox,
        "heatmap": heatmap_resized  # 🔹 返回 heatmap
    }
