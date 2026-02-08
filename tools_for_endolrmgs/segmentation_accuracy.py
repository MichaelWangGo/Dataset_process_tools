import os
import cv2
import numpy as np
from pathlib import Path


def downsample_mask(mask, target_size=(640, 512)):
    """Downsample mask to target size."""
    return cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

def invert_mask(mask):
    """Invert mask (black becomes white, white becomes black)."""
    return 255 - mask

def calculate_metrics(pred, gt):
    """Calculate segmentation accuracy metrics."""
    pred_bin = (pred > 127).astype(np.uint8)
    gt_bin = (gt > 127).astype(np.uint8)
    
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    
    iou = intersection / union if union > 0 else 0
    dice = 2 * intersection / (pred_bin.sum() + gt_bin.sum()) if (pred_bin.sum() + gt_bin.sum()) > 0 else 0
    pixel_accuracy = (pred_bin == gt_bin).sum() / pred_bin.size
    
    return iou, dice, pixel_accuracy

def evaluate_segmentation(deva_segmentation, gt_segmentation):
    """Evaluate DEVA segmentation against ground truth."""
    deva_files = sorted(Path(deva_segmentation).glob('*.png'))
    
    ious, dices, accuracies = [], [], []
    
    for deva_file in deva_files:
        gt_file = Path(gt_segmentation) / deva_file.name
        
        if not gt_file.exists():
            print(f"Warning: GT file not found for {deva_file.name}")
            continue
        
        # Load masks
        deva_mask = cv2.imread(str(deva_file), cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(str(gt_file), cv2.IMREAD_GRAYSCALE)
        
        # Downsample DEVA mask to GT resolution (640x512) if needed
        if deva_mask.shape[:2] != gt_mask.shape[:2]:
            target_size = (gt_mask.shape[1], gt_mask.shape[0])  # (width, height)
            deva_mask = cv2.resize(deva_mask, target_size, interpolation=cv2.INTER_NEAREST)

        # Invert GT mask (instruments are black)
        gt_mask = invert_mask(gt_mask)
        
        # Calculate metrics
        iou, dice, accuracy = calculate_metrics(deva_mask, gt_mask)
        ious.append(iou)
        dices.append(dice)
        accuracies.append(accuracy)
        
        print(f"{deva_file.name}: IoU={iou:.4f}, Dice={dice:.4f}, Accuracy={accuracy:.4f}")
    
    print(f"\nAverage Metrics:")
    print(f"IoU: {np.mean(ious):.4f} ± {np.std(ious):.4f}")
    print(f"Dice: {np.mean(dices):.4f} ± {np.std(dices):.4f}")
    print(f"Pixel Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")

if __name__ == "__main__":
    deva_segmentation = '/workspace/Tracking-Anything-with-DEVA/output/stereomis/p2_0_new/binary_mask_deva'
    gt_segmentation = '/workspace/datasets/StereoMIS/P2_0/ablation_study/gt_masks'
    evaluate_segmentation(deva_segmentation, gt_segmentation)