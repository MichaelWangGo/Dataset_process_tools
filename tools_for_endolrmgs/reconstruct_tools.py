import numpy as np
import open3d as o3d
import cv2
import os
import glob
import argparse
import json
from pathlib import Path


def load_intrinsics(intrinsics_path=None, default_K=None):
    """
    Load camera intrinsics from file or use default matrix.
    
    Args:
        intrinsics_path: Path to intrinsics file (txt, npy, or json)
        default_K: Default 3x3 intrinsics matrix
    
    Returns:
        K: 3x3 camera intrinsics matrix
    """
    if intrinsics_path and os.path.exists(intrinsics_path):
        ext = os.path.splitext(intrinsics_path)[1]
        if ext == '.npy':
            K = np.load(intrinsics_path)
        elif ext == '.txt':
            K = np.loadtxt(intrinsics_path)
        elif ext == '.json':
            with open(intrinsics_path, 'r') as f:
                data = json.load(f)
                # Extract KL (left camera intrinsics)
                K = np.array(data['camera-calibration']['KL'])
        else:
            raise ValueError(f"Unsupported intrinsics format: {ext}")
        return K
    elif default_K is not None:
        return default_K
    else:
        raise ValueError("Must provide either intrinsics_path or default_K")


def create_point_cloud_from_rgbd(rgb, depth, K, mask=None, depth_scale=1.0, depth_trunc=3000.0):
    """
    Create point cloud from RGB-D image with optional mask.
    
    Args:
        rgb: HxWx3 RGB image (uint8)
        depth: HxW depth map (uint16 or float) in mm
        K: 3x3 camera intrinsics matrix
        mask: HxW binary mask (optional, 255 for valid pixels)
        depth_scale: Scale factor to convert depth to meters (set to 1.0 if depth is already in correct units)
        depth_trunc: Maximum depth value to include (in mm)
    
    Returns:
        pcd: Open3D PointCloud object
        points: Nx3 array of 3D points
        colors: Nx3 array of RGB colors [0, 1]
    """
    height, width = depth.shape
    
    # Apply mask if provided
    if mask is not None:
        depth = depth.copy()
        depth[mask != 255] = 0
    
    # Create pixel grid
    x = np.arange(width)
    y = np.arange(height)
    xx, yy = np.meshgrid(x, y)
    
    # Get valid depth pixels
    valid_mask = (depth > 0) & (depth < depth_trunc)
    x_valid = xx[valid_mask]
    y_valid = yy[valid_mask]
    z_valid = depth[valid_mask].astype(np.float32)  # Keep depth in mm, no scaling
    
    # Unproject to 3D
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    X = (x_valid - cx) * z_valid / fx
    Y = (y_valid - cy) * z_valid / fy
    Z = z_valid
    
    points = np.stack([X, Y, Z], axis=-1)
    
    # Get colors
    colors = rgb[valid_mask].astype(np.float32) / 255.0
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    return pcd, points, colors


def extract_tool_masks(mask_rgb):
    """
    Extract individual tool masks from RGB mask image.
    
    Args:
        mask_rgb: HxWx3 RGB mask image where each tool has unique color
    
    Returns:
        tool_masks: List of HxW binary masks (uint8, 255 for tool pixels)
        unique_colors: List of RGB colors corresponding to each mask
    """
    # Find unique colors (exclude black background)
    unique_colors = np.unique(mask_rgb.reshape(-1, 3), axis=0)
    unique_colors = unique_colors[~np.all(unique_colors == [0, 0, 0], axis=1)]
    
    tool_masks = []
    for color in unique_colors:
        mask = np.all(mask_rgb == color, axis=2).astype(np.uint8) * 255
        tool_masks.append(mask)
    
    return tool_masks, unique_colors


def reconstruct_tools_from_images(rgb_path, depth_path, mask_path, K, output_dir, 
                                  frame_name="frame", depth_scale=1.0, depth_trunc=3000.0,
                                  save_combined=False, save_individual=True):
    """
    Reconstruct tool point clouds from RGB, depth, and mask images.
    
    Args:
        rgb_path: Path to RGB image
        depth_path: Path to depth image
        mask_path: Path to mask image
        K: 3x3 camera intrinsics matrix
        output_dir: Directory to save output point clouds
        frame_name: Name prefix for output files
        depth_scale: Scale factor for depth (e.g., 1000 for mm to m)
        depth_trunc: Maximum depth value
        save_combined: Whether to save combined point cloud
        save_individual: Whether to save individual tool point clouds
    
    Returns:
        tool_pcds: List of point clouds for each tool
        combined_pcd: Combined point cloud of all tools
    """
    # Load images
    rgb = cv2.imread(rgb_path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED) / 256.0
    mask_rgb = cv2.imread(mask_path)
    
    if rgb is None or depth is None or mask_rgb is None:
        raise ValueError(f"Failed to load images: rgb={rgb_path}, depth={depth_path}, mask={mask_path}")
    
    # Extract individual tool masks
    tool_masks, unique_colors = extract_tool_masks(mask_rgb)
    print(f"Found {len(tool_masks)} tools in mask")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Reconstruct each tool
    tool_pcds = []
    for idx, (mask, color) in enumerate(zip(tool_masks, unique_colors)):
        print(f"Reconstructing tool {idx} (color: {color})...")
        
        # Create point cloud for this tool
        pcd, points, colors = create_point_cloud_from_rgbd(
            rgb, depth, K, mask=mask, 
            depth_scale=depth_scale, 
            depth_trunc=depth_trunc
        )
        
        tool_pcds.append(pcd)
        
        # Save individual tool point cloud
        if save_individual:
            output_path = os.path.join(output_dir, f"{frame_name}_tool{idx}.ply")
            o3d.io.write_point_cloud(output_path, pcd)
            print(f"  Saved: {output_path} ({len(points)} points)")
    
    # Combine all tools
    combined_pcd = tool_pcds[0]
    for pcd in tool_pcds[1:]:
        combined_pcd = combined_pcd + pcd
    
    # Save combined point cloud
    if save_combined:
        output_path = os.path.join(output_dir, f"{frame_name}_combined.ply")
        o3d.io.write_point_cloud(output_path, combined_pcd)
        print(f"Saved combined: {output_path} ({len(combined_pcd.points)} points)")
    
    return tool_pcds, combined_pcd


def batch_reconstruct(rgb_dir, depth_dir, mask_dir, output_dir, K, 
                     rgb_pattern="*.png", depth_pattern="*.png", mask_pattern="*.png",
                     depth_scale=1.0, depth_trunc=3000.0):
    """
    Batch reconstruct tools from multiple frames.
    
    Args:
        rgb_dir: Directory containing RGB images
        depth_dir: Directory containing depth images
        mask_dir: Directory containing mask images
        output_dir: Directory to save reconstructed point clouds
        K: 3x3 camera intrinsics matrix
        rgb_pattern: Glob pattern for RGB files
        depth_pattern: Glob pattern for depth files
        mask_pattern: Glob pattern for mask files
        depth_scale: Scale factor for depth
        depth_trunc: Maximum depth value
    """
    # Find all RGB files
    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, rgb_pattern)))
    print(f"Found {len(rgb_files)} RGB images")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for rgb_path in rgb_files:
        # Get frame name
        frame_name = Path(rgb_path).stem
        
        # Find corresponding depth and mask files
        depth_path = os.path.join(depth_dir, f"{frame_name}.png")
        mask_path = os.path.join(mask_dir, f"{frame_name}.png")
        
        # Try alternative extensions if not found
        if not os.path.exists(depth_path):
            for ext in ['.tiff', '.tif', '.exr']:
                alt_path = os.path.join(depth_dir, f"{frame_name}{ext}")
                if os.path.exists(alt_path):
                    depth_path = alt_path
                    break
        
        if not os.path.exists(depth_path):
            print(f"Skipping {frame_name}: depth not found")
            continue
        if not os.path.exists(mask_path):
            print(f"Skipping {frame_name}: mask not found")
            continue
        
        print(f"\nProcessing {frame_name}...")
        try:
            reconstruct_tools_from_images(
                rgb_path, depth_path, mask_path, K, output_dir,
                frame_name=frame_name,
                depth_scale=depth_scale,
                depth_trunc=depth_trunc
            )
        except Exception as e:
            print(f"Error processing {frame_name}: {e}")


def main():
    # Define directories for endonerf pulling dataset
    rgb_dir = "/workspace/datasets/endolrm_dataset/scared/dataset_6/data/left_finalpass"
    depth_dir = "/workspace/datasets/endolrm_dataset/scared/dataset_6/data/depth"
    mask_dir = "/workspace/datasets/endolrm_dataset/scared/dataset_6/data/binary_mask_deva"
    camera_intrinsic = "/workspace/datasets/endolrm_dataset/scared/dataset_6/data/frame_data.json"
    output_dir = "/workspace/datasets/endolrm_dataset/scared/dataset_6/reconstructed_tools"
    
    # Load camera intrinsics from JSON file
    K = load_intrinsics(camera_intrinsic)
    
    print(f"Camera intrinsics:\n{K}")
    
    # Find all RGB files
    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
    print(f"Found {len(rgb_files)} RGB images")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each frame one by one
    for rgb_path in rgb_files:
        frame_name = Path(rgb_path).stem
        
        # Find corresponding depth and mask files
        depth_path = os.path.join(depth_dir, f"{frame_name}.png")
        mask_path = os.path.join(mask_dir, f"{frame_name}.png")
        
        if not os.path.exists(depth_path):
            print(f"Skipping {frame_name}: depth not found")
            continue
        if not os.path.exists(mask_path):
            print(f"Skipping {frame_name}: mask not found")
            continue
        
        print(f"\nProcessing {frame_name}...")
        try:
            tool_pcds, combined_pcd = reconstruct_tools_from_images(
                rgb_path, depth_path, mask_path, K, output_dir,
                frame_name=frame_name,
                depth_scale=1.0,
                depth_trunc=5000.0,
                save_combined=False,
                save_individual=True
            )
            print(f"Successfully processed {frame_name}")
        except Exception as e:
            print(f"Error processing {frame_name}: {e}")
    
    print("\nReconstruction complete!")


if __name__ == "__main__":
    main()


