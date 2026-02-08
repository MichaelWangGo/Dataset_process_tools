import cv2
import numpy as np
import matplotlib.pyplot as plt

# 读取单通道图片
image_path = '/workspace/dataset/endonerf/pulling/depth_2/frame-000000.color.png'  # 请将此路径替换为您的图片路径
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# 检查图片是否成功读取
if image is None:
    print("图片未能成功读取。请检查路径是否正确。")
else:
    # 打印图片的基本信息
    print(f"图片尺寸: {image.shape}")
    print(f"图片数据类型: {image.dtype}")

    # 计算像素值的统计信息
    unique, counts = np.unique(image, return_counts=True)
    pixel_stats = dict(zip(unique, counts))

    # 打印统计信息
    for pixel_value, count in pixel_stats.items():
        print(f"像素值: {pixel_value}, 计数: {count}")

    
