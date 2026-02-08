import cv2
import os

def convert_16bit_to_8bit(image):
    # 将16位图像缩放到0-255范围并转换为8位
    image_8bit = (image / 256).astype('uint8')
    return image_8bit

def process_images_in_directory(directory_path):
    # 检查输出目录是否存在，不存在则创建
    output_directory = os.path.join(directory_path, 'converted_8bit')
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # 遍历目录中的所有文件
    for filename in os.listdir(directory_path):
        if filename.endswith('.png'):
            # 构建完整的文件路径
            file_path = os.path.join(directory_path, filename)
            
            # 读取图像，确保读取的是16位图像
            image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                print(f"无法读取图片: {file_path}")
                continue
            if image.dtype != 'uint16':
                print(f"图片不是16位: {file_path}")
                continue

            # 将16位图像转换为8位
            image_8bit = convert_16bit_to_8bit(image)
            
            # 构建保存的文件路径
            save_path = os.path.join(output_directory, filename)
            
            # 保存8位图像
            cv2.imwrite(save_path, image_8bit)
            print(f"已保存转换后的图片: {save_path}")

# 指定包含16位PNG图像的目录路径
directory_path = '/workspace/dataset/endonerf/pulling/depth_scared'  # 请将此路径替换为您的目录路径

# 处理目录中的所有图片
process_images_in_directory(directory_path)

