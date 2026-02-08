import cv2
import os
import numpy as np

mask_dir = "/workspace/dataset/endolrm_dataset/endonerf/pulling/binary_mask_deva"
image_dir = "/workspace/dataset/endolrm_dataset/endonerf/pulling/images"
output_dir = "/workspace/dataset/endolrm_dataset/endonerf/pulling/tools_segmented"

def segment_objects(mask_path, image_path, output_path):
    # Read the mask and image
    mask_rgb = cv2.imread(mask_path)
    image = cv2.imread(image_path)
    
    # Find unique colors in mask, excluding black (background)
    unique_colors = np.unique(mask_rgb.reshape(-1, 3), axis=0)
    unique_colors = unique_colors[~np.all(unique_colors == [0, 0, 0], axis=1)]
    
    # Process each unique color
    for idx, color in enumerate(unique_colors):
        # Create binary mask for current color
        mask = np.all(mask_rgb == color, axis=2).astype(np.uint8) * 255
        
        # Apply mask to original image
        result = cv2.bitwise_and(image, image, mask=~mask)
        
        # Save result
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        cv2.imwrite(os.path.join(output_path, f"{base_name}_obj{idx+1}.png"), result)

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Process all images
for mask_name in os.listdir(mask_dir):
    if mask_name.endswith(('.png', '.jpg', '.jpeg')):
        image_name = mask_name  # Assuming mask and image have same name
        mask_path = os.path.join(mask_dir, mask_name)
        image_path = os.path.join(image_dir, image_name)
        
        if os.path.exists(image_path):
            segment_objects(mask_path, image_path, output_dir)