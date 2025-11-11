import torch
import torchxrayvision as xrv
from PIL import Image
import numpy as np

try:
    from torchcam.methods import SmoothGradCAMpp
    TORCHCAM_AVAILABLE = True
except ImportError:
    TORCHCAM_AVAILABLE = False
CAM_EXTRACTOR = None
CLASSIFIER_MODEL = None
CLASSIFIER_LABELS = None

def _init_cam():
    global CAM_EXTRACTOR, CLASSIFIER_MODEL, CLASSIFIER_LABELS
    
    if not TORCHCAM_AVAILABLE:
        raise RuntimeError("torchcam not installed.")
    try:
        from models.classifier import MODEL, CHEXPERT_14_LABELS
        if MODEL is None:
            raise RuntimeError("Classifier model not loaded.")
        CLASSIFIER_MODEL = MODEL
        CLASSIFIER_LABELS = CHEXPERT_14_LABELS
    except Exception as e:
        raise RuntimeError(f"Failed to access classifier: {e}")
    
    target_layer = "features.norm5"
    print(f"Using CAM target layer: {target_layer}")
    CAM_EXTRACTOR = SmoothGradCAMpp(CLASSIFIER_MODEL, target_layer=target_layer)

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

def run_visual_grounding(image, finding: str):
    """CAM-based weakly-supervised grounding"""
    global CAM_EXTRACTOR
    
    if CAM_EXTRACTOR is None:
        _init_cam()
    
    if finding not in CLASSIFIER_LABELS:
        raise ValueError(f"Finding '{finding}' not in: {CLASSIFIER_LABELS}")

    if image.mode != 'L':
        image = image.convert('L')
    img_np = np.array(image)
    img_norm = xrv.datasets.normalize(img_np, 255)
    img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float()
    img_tensor = torch.nn.functional.interpolate(img_tensor, size=(224, 224), mode='bilinear')
    img_tensor.requires_grad_(True)

    with torch.enable_grad():
        logits = CLASSIFIER_MODEL(img_tensor)
        class_idx = CLASSIFIER_LABELS.index(finding)
        activation_map = CAM_EXTRACTOR(class_idx, logits) 
    
    heatmap = activation_map[0].squeeze(0).cpu().numpy()
    heatmap = np.array(Image.fromarray(heatmap).resize(image.size, Image.BILINEAR))
    bbox = _get_bbox_from_heatmap(heatmap, threshold=0.3)
    
    return {
        "type": "bbox",
        "data": bbox 
    }