import cv2
import numpy as np
import os
import json

# Load calibration data
def load_calibration(calib_path):
    with open(calib_path, 'r') as f:
        calib_data = json.load(f)
    
    # Extract camera calibration parameters
    calib = calib_data['camera-calibration']
    
    # Extract left camera matrix (KL)
    K_left = np.array(calib['KL'], dtype=np.float32)  # keep as 3x3, no reshape
    
    # Extract baseline from translation vector T (in mm)
    T = np.array(calib['T'], dtype=np.float32).squeeze()
    baseline = float(abs(T[0]))  # Baseline is the x-component of translation (mm)
    
    return K_left, baseline

# Define paths
root_path = "/workspace/Bidirectional-SemiSupervised/stereomis_results/p3/disparity"
output_path = "/workspace/datasets/StereoMIS/P3/exp_frames/depth"
calib_path = "/workspace/datasets/StereoMIS/P3/exp_frames/frame_data.json"

# Load calibration
K_left, baseline = load_calibration(calib_path)
focal_length = float(K_left[0, 0])  # Using focal length from left camera calibration (pixels)
B = baseline  # Baseline in mm from calibration

# Set according to how disparity is encoded:
# - If disparities are raw pixels -> 1.0
# - If OpenCV StereoBM/SGBM (fixed-point Q=4) -> 16.0
DISPARITY_SCALE = 1.0

def disparity_to_depth(disparity_map, focal_length, baseline, disp_scale=DISPARITY_SCALE, invalid_value=0.0):
    # Compute depth only where disparity > 0; keep others as invalid_value (e.g., 0)
    disp = disparity_map.astype(np.float32) / float(disp_scale)
    depth = np.full(disp.shape, invalid_value, dtype=np.float32)
    valid = disp > 0.0
    depth[valid] = (focal_length * baseline) / disp[valid]  # depth in mm (px*mm/px)
    return depth

# Create output directory if it doesn't exist
if not os.path.exists(output_path):
    os.makedirs(output_path)

# Process all PNG files
for file_name in sorted(os.listdir(root_path)):
    if file_name.lower().endswith('.png'):
        file_path = os.path.join(root_path, file_name)
        
        # Read disparity map preserving bit depth
        disparity_map = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)/256.0
        if disparity_map is None:
            print(f"Could not read file {file_path}")
            continue
        # print("disparity min/max:", disparity_map.min(), disparity_map.max())
        # Calculate depth (in mm)
        depth_map_mm = disparity_to_depth(disparity_map, focal_length, B)
        print("depth min/max (mm):", depth_map_mm[depth_map_mm > 0].min(), depth_map_mm.max())
        
        # Save as 16-bit PNG in millimeters (0 for invalid)
        # depth_u16 = np.clip(depth_map_mm, 0, np.iinfo(np.uint16).max).astype(np.uint16)
        output_file_path = os.path.join(output_path, file_name)
        cv2.imwrite(output_file_path, depth_map_mm)

