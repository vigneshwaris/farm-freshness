'''Integrates YOLOv8m-seg for object localization and background isolation/masking.  Extracts the Region of Interest ($\mathrm{ROI}$) or full processed bounding region.  Runs the CNN Fresh/Rotten classifier, applies Softmax probabilities, and determines class label with confidence.  Queries reference nutritional composition records per portion mass.  Python'''

"""
inference.py
End-to-end inference script combining YOLOv8m-seg localization and CNN Fresh/Rotten classification.
"""

import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from ultralytics import YOLO

from preprocess import preprocess_numpy_image, DEFAULT_INPUT_SIZE


# Reference nutritional database per 100g (lookup reference values)
NUTRITION_DATABASE = {
    "tomato": {"energy_kcal": 18, "protein_g": 0.9, "carbs_g": 3.9, "fat_g": 0.2},
    "mango":  {"energy_kcal": 60, "protein_g": 0.8, "carbs_g": 15.0, "fat_g": 0.4},
    "banana": {"energy_kcal": 89, "protein_g": 1.1, "carbs_g": 22.8, "fat_g": 0.3}
}

CLASS_NAMES = ["Fresh", "Rotten"]


def load_classifier(weights_path, num_classes=2, device="cpu"):
    """
    Initialises the CNN architecture (e.g. ResNet18 / MobileNetV2) and loads trained weights.
    """
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    if weights_path and os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"[*] Loaded classifier weights from {weights_path}")
    else:
        print("[!] No custom classifier weights found. Running in demo mode.")
        
    model.to(device)
    model.eval()
    return model


def get_nutrition_info(fruit_name, portion_mass_g=100.0):
    """
    Scales reference nutritional database entries by portion mass.
    """
    fruit_key = fruit_name.lower()
    if fruit_key not in NUTRITION_DATABASE:
        return None
    
    base_info = NUTRITION_DATABASE[fruit_key]
    scale_factor = portion_mass_g / 100.0
    
    return {k: round(v * scale_factor, 2) for k, v in base_info.items()}


def run_pipeline(image_path, seg_model_path="yolov8m-seg.pt", cls_weights_path="vision/model_weights/freshness_cnn.pth",
                 fruit_type="tomato", portion_mass=100.0, conf_thresh=0.25, device="cpu"):
    """
    Executes the full pipeline: Localisation -> Region Extraction -> Classification -> Nutrition Lookup.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")

    image_bgr = cv2.imread(image_path)
    h_orig, w_orig = image_bgr.shape[:2]

    # Step 1: Object Localisation using YOLOv8m-seg
    print(f"[*] Running YOLOv8m-seg localisation on {image_path}...")
    seg_model = YOLO(seg_model_path)
    results = seg_model.predict(source=image_bgr, conf=conf_thresh, verbose=False)[0]

    masked_roi_bgr = image_bgr.copy()
    box_coords = None

    if results.boxes is not None and len(results.boxes) > 0:
        # Extract the highest-confidence detected object
        best_box_idx = int(torch.argmax(results.boxes.conf).item())
        box_coords = results.boxes.xyxy[best_box_idx].cpu().numpy().astype(int)
        
        # Apply binary instance segmentation mask if available
        if results.masks is not None and len(results.masks) > 0:
            mask = results.masks.data[best_box_idx].cpu().numpy()
            mask_resized = cv2.resize(mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
            # Broadcast mask across colour channels
            binary_mask = (mask_resized > 0.5).astype(np.uint8)[:, :, None]
            masked_roi_bgr = image_bgr * binary_mask
            
        x1, y1, x2, y2 = box_coords
        crop_target = masked_roi_bgr[max(0, y1):min(h_orig, y2), max(0, x1):min(w_orig, x2)]
        if crop_target.size == 0:
            crop_target = image_bgr
    else:
        print("[!] No object detected above confidence threshold. Processing full image.")
        crop_target = image_bgr

    # Step 2: Preprocess Crop for Freshness Classification
    input_tensor = preprocess_numpy_image(crop_target, img_size=DEFAULT_INPUT_SIZE).to(device)

    # Step 3: CNN Inference & Softmax Probabilities
    cls_model = load_classifier(cls_weights_path, device=device)
    with torch.no_grad():
        logits = cls_model(input_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)
        
        pred_idx = torch.argmax(probabilities).item()
        confidence = probabilities[pred_idx].item()
        predicted_class = CLASS_NAMES[pred_idx]

    # Step 4: Nutritional Database Scaling
    nutrition_record = get_nutrition_info(fruit_type, portion_mass_g=portion_mass)

    # Display Consolidated Result Record
    print("\n================ ASSESSMENT RESULT ================")
    print(f" Fruit Type         : {fruit_type.capitalize()}")
    print(f" Portion Mass       : {portion_mass} g")
    print(f" Predicted Condition: {predicted_class}")
    print(f" Visual Confidence  : {confidence * 100:.2f}%")
    print(f" Class Probabilities: Fresh: {probabilities[0].item()*100:.2f}%, Rotten: {probabilities[1].item()*100:.2f}%")
    if nutrition_record:
        print(f" Nutritional Info   : {nutrition_record}")
    print("===================================================\n")

    return {
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities.cpu().numpy().tolist(),
        "nutrition": nutrition_record
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Food Freshness Classification & Localisation Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Path to input food image")
    parser.add_argument("--seg_model", type=str, default="yolov8m-seg.pt", help="Path to YOLOv8m-seg model")
    parser.add_argument("--cls_weights", type=str, default="vision/model_weights/freshness_cnn.pth", help="Path to CNN weights")
    parser.add_argument("--fruit", type=str, default="tomato", choices=["tomato", "mango", "banana"], help="Target fruit name")
    parser.add_argument("--mass", type=float, default=100.0, help="Portion mass in grams")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cpu/cuda)")

    args = parser.parse_args()
    run_pipeline(
        image_path=args.image,
        seg_model_path=args.seg_model,
        cls_weights_path=args.cls_weights,
        fruit_type=args.fruit,
        portion_mass=args.mass,
        device=args.device
    )