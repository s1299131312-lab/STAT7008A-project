import torch
import torchxrayvision as xrv
from PIL import Image
import numpy as np

CHEXPERT_14_LABELS = [
    'No Finding',
    'Enlarged Cardiomediastinum',
    'Cardiomegaly',
    'Lung Opacity',
    'Lung Lesion',
    'Edema',
    'Consolidation',
    'Pneumonia',
    'Atelectasis',
    'Pneumothorax',
    'Effusion',
    'Pleural Other',
    'Fracture',
    'Support Devices'
]

MODEL = None
try:
    MODEL = xrv.models.DenseNet(weights="densenet121-res224-all")
    MODEL.eval()
    print("✅ Loaded XRV 'all' model (18 labels)")
except Exception as e:
    raise RuntimeError(f"Install torchxrayvision>=0.0.42: {e}")

def run_chexpert_classification(image: Image.Image):
    if image.mode != 'L':
        image = image.convert('L')
    img_np = np.array(image)
    img_normalized = xrv.datasets.normalize(img_np, 255)
    img_tensor = torch.from_numpy(img_normalized).unsqueeze(0).unsqueeze(0).float()
    img_tensor = torch.nn.functional.interpolate(img_tensor, size=(224, 224), mode='bilinear')

    with torch.no_grad():
        logits = MODEL(img_tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()

    xrv_labels = MODEL.pathologies
    xrv_prob = {label: float(p) for label, p in zip(xrv_labels, probs)}

    result = {}
    result['No Finding'] = 0.0  
    result['Enlarged Cardiomediastinum'] = xrv_prob.get('Enlarged Cardiomediastinum', 0.0)
    result['Cardiomegaly'] = xrv_prob.get('Cardiomegaly', 0.0)
    result['Lung Opacity'] = max(
        xrv_prob.get('Infiltration', 0.0),
        xrv_prob.get('Consolidation', 0.0),
        xrv_prob.get('Lung Opacity', 0.0)
    )
    result['Lung Lesion'] = max(xrv_prob.get('Mass', 0.0), xrv_prob.get('Nodule', 0.0))
    result['Edema'] = xrv_prob.get('Edema', 0.0)
    result['Consolidation'] = xrv_prob.get('Consolidation', 0.0)
    result['Pneumonia'] = xrv_prob.get('Pneumonia', 0.0)
    result['Atelectasis'] = xrv_prob.get('Atelectasis', 0.0)
    result['Pneumothorax'] = xrv_prob.get('Pneumothorax', 0.0)
    result['Effusion'] = xrv_prob.get('Effusion', 0.0)
    result['Pleural Other'] = xrv_prob.get('Pleural_Thickening', 0.0)  
    result['Fracture'] = xrv_prob.get('Fracture', 0.0)
    result['Support Devices'] = xrv_prob.get('Support Devices', 0.0)

    max_abnormal = max(v for k, v in result.items() if k != 'No Finding')
    result['No Finding'] = max(0.0, 1.0 - max_abnormal)

    return result