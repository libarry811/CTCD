import os
import cv2
import numpy as np
from tqdm import tqdm

def crop_image(img_path, save_dir, patch_size=256):
    img = cv2.imread(img_path)
    if img is None: return
    
    h, w = img.shape[:2]
    count = 0
    # 按照 256 的步长进行切割
    for i in range(0, h, patch_size):
        for j in range(0, w, patch_size):
            if i + patch_size <= h and j + patch_size <= w:
                patch = img[i:i+patch_size, j:j+patch_size]
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                # 保存为: 原文件名_序号.png
                save_path = os.path.join(save_dir, f"{base_name}_{count}.png")
                cv2.imwrite(save_path, patch)
                count += 1

def process_dsifn(root_path, split='train'):
    # 定义需要处理的子文件夹 (t1, t2, 以及你选定的 mask 文件夹)
    sub_folders = ['t1', 't2', 'mask'] # 这里的 mask 文件夹应指向原始 512 的那个
    
    for folder in sub_folders:
        src_dir = os.path.join(root_path, split, folder)
        dst_dir = os.path.join(root_path, split, folder + "_cropped")
        os.makedirs(dst_dir, exist_ok=True)
        
        print(f"正在处理: {src_dir}")
        files = [f for f in os.listdir(src_dir) if f.endswith(('.png', '.jpg'))]
        
        for f in tqdm(files):
            crop_image(os.path.join(src_dir, f), dst_dir)

if __name__ == '__main__':
    # 修改为你 DSIFN 的真实根目录
    dsifn_root = "D:/DeepLearning/dataset/DSIFN"
    process_dsifn(dsifn_root, 'train')
    process_dsifn(dsifn_root, 'val')
    print("切分完成！请记得重新运行 make_list.py 生成新的 .txt 列表。")