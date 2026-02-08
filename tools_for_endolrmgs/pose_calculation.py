import numpy as np
import cv2
import json

def load_camera_parameters(calib_file):
    """
    Load camera parameters from calibration JSON file
    
    Parameters:
    - calib_file: Path to calibration JSON file
    
    Returns:
    - camera_matrix: Camera intrinsic matrix (3, 3)
    """
    with open(calib_file, 'r') as f:
        calib_data = json.load(f)
    
    # Extract camera matrix K1
    K1_data = calib_data['K1']['data']
    camera_matrix = np.array(K1_data).reshape(3, 3)
    
    return camera_matrix

def find_matching_points(img_left, img_right):
    """
    Find matching points between left and right images using SIFT
    
    Parameters:
    - img_left: Left camera image
    - img_right: Right camera image
    
    Returns:
    - pts_left: Matched points in left image (N, 2)
    - pts_right: Matched points in right image (N, 2)
    """
    # Initialize SIFT detector
    sift = cv2.SIFT_create()
    
    # Find keypoints and descriptors
    kp1, des1 = sift.detectAndCompute(img_left, None)
    kp2, des2 = sift.detectAndCompute(img_right, None)
    
    # FLANN parameters for matching
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    # Match descriptors
    matches = flann.knnMatch(des1, des2, k=2)
    
    # Apply Lowe's ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)
    
    # Extract matched point coordinates
    pts_left = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts_right = np.float32([kp2[m.trainIdx].pt for m in good_matches])
    
    return pts_left, pts_right

def compute_relative_pose(pts_left, pts_right, camera_matrix_left, camera_matrix_right):
    """
    计算左右相机之间的相对姿态（R 和 t）

    参数:
    - pts_left: 左相机视图的2D点，形状为(N, 2)
    - pts_right: 右相机视图的2D点，形状为(N, 2)
    - camera_matrix_left: 左相机内参矩阵，形状为(3, 3)
    - camera_matrix_right: 右相机内参矩阵，形状为(3, 3)

    返回:
    - R: 旋转矩阵，形状为(3, 3)
    - t: 平移向量，形状为(3, 1)
    """
    # 计算本质矩阵 E
    E, mask = cv2.findEssentialMat(pts_left, pts_right, camera_matrix_left, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    
    # 从本质矩阵中恢复相对姿态
    _, R, t, _ = cv2.recoverPose(E, pts_left, pts_right, camera_matrix_left)

    return R, t

def get_stereo_pose(left_image_path, right_image_path, calib_file):
    """
    Compute relative pose between two stereo images using calibration file
    
    Parameters:
    - left_image_path: Path to left camera image
    - right_image_path: Path to right camera image
    - calib_file: Path to calibration JSON file
    
    Returns:
    - R: Rotation matrix (3, 3)
    - t: Translation vector (3, 1)
    """
    # Load camera parameters
    camera_matrix = load_camera_parameters(calib_file)
    
    # Read images
    img_left = cv2.imread(left_image_path, cv2.IMREAD_GRAYSCALE)
    img_right = cv2.imread(right_image_path, cv2.IMREAD_GRAYSCALE)
    
    if img_left is None or img_right is None:
        raise ValueError("Could not read one or both images")
    
    # Find matching points
    pts_left, pts_right = find_matching_points(img_left, img_right)
    
    if len(pts_left) < 5:
        raise ValueError("Not enough matching points found")
    
    # Compute relative pose using the same camera matrix for both images
    # since they're from the same camera model
    R, t = compute_relative_pose(pts_left, pts_right, camera_matrix, camera_matrix)
    
    return R, t

# Example usage
if __name__ == "__main__":
    left_image_path = '/workspace/dataset/endolrm_dataset/endonerf/pulling/images/frame-000002.color.png'
    right_image_path = '/workspace/dataset/endolrm_dataset/endonerf/pulling/images_right/000002.png'
    calib_file = '/workspace/dataset/endolrm_dataset/endonerf/calib.json'
    
    # Calculate relative pose
    R, t = get_stereo_pose(left_image_path, right_image_path, calib_file)
    
    print("Rotation Matrix (R):")
    print(R)
    print("Translation Vector (t):")
    print(t)