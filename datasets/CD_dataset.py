"""
变化检测数据集 - 修复版 (兼容 DSIFN/LEVIR/CDD/WHUCD)
主要功能：自动识别数据集类型并匹配路径，统一标签格式，支持数据增强。
"""

import os
from PIL import Image
import numpy as np
from torch.utils import data
from datasets.data_utils import CDDataAugmentation  # 导入自定义的数据增强工具

"""
默认全局配置 (针对 CDD 等标准数据集)
如果检测到 DSIFN 或 LEVIR，代码内部会根据特定目录结构覆盖这些配置
"""
IMG_FOLDER_NAME = "A"          # 第一时相图像文件夹名
IMG_POST_FOLDER_NAME = 'B'     # 第二时相图像文件夹名
LIST_FOLDER_NAME = 'list'      # 存放训练/验证名单的文件夹名
ANNOT_FOLDER_NAME = "label"    # 默认标签文件夹名

IGNORE = 255                   # 忽略的像素值
label_suffix = '.png'          # 标签文件默认后缀

def load_img_name_list(dataset_path):
    """
    从 txt 文件加载图像文件名列表
    :param dataset_path: txt 列表文件的完整路径
    :return: 清洗后的文件名数组
    """
    # 使用 numpy 加载文本，注意：此处原代码中写 np.str_ 是为了兼容性
    img_name_list = np.loadtxt(dataset_path, dtype=np.str_)
    if img_name_list.ndim == 2:
        # 如果 txt 有多列（如文件名和标签），只取第一列（文件名）
        img_name_list = img_name_list[:, 0]
    
    # 清洗逻辑：即便 txt 里写的是绝对路径或子路径，也只提取最后的文件名
    clean_list = [os.path.basename(str(name)) for name in img_name_list]
    return np.array(clean_list)

def load_image_label_list_from_npy(npy_path, img_name_list):
    """(备用函数) 从 npy 字典文件中加载图片对应的标签列表"""
    cls_labels_dict = np.load(npy_path, allow_pickle=True).item()
    return [cls_labels_dict[img_name] for img_name in img_name_list]

# 以下三个函数为默认路径获取逻辑，但在 CDDataset 中多被自定义分支覆盖
def get_img_post_path(root_dir, img_name):
    return os.path.join(root_dir, IMG_POST_FOLDER_NAME, img_name)

def get_img_path(root_dir, img_name):
    return os.path.join(root_dir, IMG_FOLDER_NAME, img_name)

def get_label_path(root_dir, img_name):
    return os.path.join(root_dir, ANNOT_FOLDER_NAME, img_name)


class ImageDataset(data.Dataset):
    """
    变化检测基础数据集类 (主要处理图像 A 和 B 的读取框架)
    """
    def __init__(self, root_dir, split='train', img_size=256, is_train=True, to_tensor=True):
        super(ImageDataset, self).__init__()
        self.root_dir = root_dir    # 数据集根目录
        self.img_size = img_size    # 目标图像尺寸
        self.split = split          # 阶段：'train' | 'val' | 'test'
        # 拼接列表文件路径，如：root_dir/list/train.txt
        self.list_path = os.path.join(self.root_dir, LIST_FOLDER_NAME, self.split + '.txt')
        
        # 检查列表文件是否存在
        if not os.path.exists(self.list_path):
             raise FileNotFoundError(f"找不到列表文件: {self.list_path}")

        # 加载文件名列表
        self.img_name_list = load_img_name_list(self.list_path)
        self.A_size = len(self.img_name_list)  # 数据集样本总数
        self.to_tensor = to_tensor             # 是否在增强后转为 Tensor

        # 初始化数据增强模块
        if is_train:
            # 训练集：启用随机水平翻转、垂直翻转、随机裁剪和模糊
            self.augm = CDDataAugmentation(
                img_size=self.img_size,
                with_random_hflip=True,
                with_random_vflip=True,
                with_scale_random_crop=True,
                with_random_blur=True,
            )
        else:
            # 验证/测试集：仅调整图像尺寸
            self.augm = CDDataAugmentation(img_size=self.img_size)

    def __len__(self):
        """返回数据集样本总数"""
        return self.A_size


class CDDataset(ImageDataset):
    """
    带标签的变化检测数据集类 (继承自 ImageDataset)
    """
    def __init__(self, root_dir, img_size, split='train', is_train=True, label_transform=None,
                 to_tensor=True):
        # 调用父类构造函数
        super(CDDataset, self).__init__(root_dir, img_size=img_size, split=split, is_train=is_train,
                                        to_tensor=to_tensor)
        self.label_transform = label_transform  # 是否进行标签归一化 (如 'norm')

    def __getitem__(self, index):
        """
        核心方法：根据索引读取对应的图像 A、B 和标签 L
        """
        name = self.img_name_list[index]  # 当前样本文件名
        A_path = None
        B_path = None
        L_path = None

        # ==========================================
        # 路径识别逻辑分支 1: 针对 DSIFN 数据集
        # ==========================================
        if 'DSIFN' in self.root_dir:
            # DSIFN 结构通常为：root/train/t1_cropped/文件名.png
            A_path = os.path.join(self.root_dir, self.split, 't1_cropped', name)
            B_path = os.path.join(self.root_dir, self.split, 't2_cropped', name)
            
            label_name = name
            # 兼容性处理：如果列表里记录是 .jpg，但切片后的标签通常是 .png
            if label_name.endswith('.jpg'):
                label_name = label_name.replace('.jpg', '.png')
            
            L_path = os.path.join(self.root_dir, self.split, 'mask_cropped', label_name)

        # ==========================================
        # 路径识别逻辑分支 2: 针对 LEVIR 数据集
        # ==========================================
        elif 'LEVIR' in self.root_dir:
            # LEVIR 结构通常为：root/train_cropped/A/文件名.png
            A_path = os.path.join(self.root_dir, self.split + '_cropped', 'A', name)
            B_path = os.path.join(self.root_dir, self.split + '_cropped', 'B', name)
            L_path = os.path.join(self.root_dir, self.split + '_cropped', 'label', name)

        # ==========================================
        # 路径识别逻辑分支 3: 针对 CDD 数据集
        # ==========================================
        elif 'CDD' in self.root_dir:
            # CDD 结构通常为：root/train/A/文件名.png，标签目录可能叫 OUT
            A_path = os.path.join(self.root_dir, self.split, 'A', name)
            B_path = os.path.join(self.root_dir, self.split, 'B', name)
            L_path = os.path.join(self.root_dir, self.split, 'OUT', name)

        # ==========================================
        # 路径识别逻辑分支 4: 针对 WHUCD 数据集
        # ==========================================
        elif 'WHUCD' in self.root_dir:
            A_path = os.path.join(self.root_dir, self.split + '_cropped', 'A', name)
            B_path = os.path.join(self.root_dir, self.split + '_cropped', 'B', name)
            L_path = os.path.join(self.root_dir, self.split + '_cropped', 'OUT', name) 

        # ==========================================
        # 读取图片和标签逻辑
        # ==========================================
        try:
            # 读取双时相彩色图
            img = np.asarray(Image.open(A_path).convert('RGB'))
            img_B = np.asarray(Image.open(B_path).convert('RGB'))
            
            # 【关键修复】将标签强制转为单通道灰度图 ('L')
            # 这一步非常重要，防止标签因带有 RGB 三通道而导致 CrossEntropyLoss 报错
            label = np.array(Image.open(L_path).convert('L'), dtype=np.uint8)
            
        except FileNotFoundError as e:
            # 友好的错误提示，方便调试路径问题
            print(f"\n❌ [读取失败] 找不到文件！")
            print(f"  - 图片名: {name}")
            print(f"  - 尝试读取路径: {L_path}")
            raise e

        # ==========================================
        # 标签归一化 (将 0/255 映射为 0/1)
        # ==========================================
        if self.label_transform == 'norm':
            # 使用 128 作为阈值：亮度 >= 128 的像素设为 1 (变化)，否则设为 0 (未变化)
            label = (label >= 128).astype('uint8')

        # 同步对 A、B 和 Label 应用数据增强变换
        [img, img_B], [label] = self.augm.transform([img, img_B], [label], to_tensor=self.to_tensor)
        
        # 返回模型所需的字典格式
        return {'name': name, 'A': img, 'B': img_B, 'L': label}