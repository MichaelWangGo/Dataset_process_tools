import os
from pathlib import Path
import re

def rename_images_numerically(folder_path):
    """
    Read .png images from folder and rename them in numerical order.
    
    Args:
        folder_path: Path to the folder containing images
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"Error: Folder {folder_path} does not exist")
        return
    
    # Get all .png files
    png_files = list(folder.glob("*.png"))
    
    if not png_files:
        print(f"No .png files found in {folder_path}")
        return
    
    # Extract numbers from filenames and sort numerically
    def get_number(filepath):
        try:
            # Use regex to extract the numeric part, ignoring trailing non-numeric characters
            match = re.search(r'(\d+)', filepath.stem)
            if match:
                return int(match.group(1))
            return float('inf')
        except ValueError:
            return float('inf')
    
    # Sort files by their numeric value
    sorted_files = sorted(png_files, key=get_number)
    
    # Create mapping of old names to new names
    rename_mapping = []
    for idx, old_path in enumerate(sorted_files):
        new_name = folder / f"frame_{idx:05d}.png"
        rename_mapping.append((old_path, new_name))
    
    # Rename files one by one, starting from the end to avoid conflicts
    for old_path, new_path in reversed(rename_mapping):
        if old_path != new_path:
            old_path.rename(new_path)
            print(f"Renamed: {old_path.name} -> {new_path.name}")
    
    print(f"\nSuccessfully renamed {len(sorted_files)} files")

if __name__ == "__main__":
    folder_path = "/workspace/datasets/endolrm_dataset/stereomis/p2_4_new/right_finalpass"
    rename_images_numerically(folder_path)
