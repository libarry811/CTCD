import random
import numpy as np

from PIL import Image
from PIL import ImageFilter

import torchvision.transforms.functional as TF
from torchvision import transforms
import torch


def to_tensor_and_norm(imgs, labels):
    # to tensor
    """
    将图像和标签转为Tensor并进行归一化

    参数：
        imgs:  list of PIL Image
        labels: list of PIL Image

    返回：
        imgs:   list of Tensor [C,H,W]
        labels: list of Tensor [1,H,W]
    """
    # 1️⃣ 图像转为Tensor，数值范围从[0,255]变为[0,1]
    imgs = [TF.to_tensor(img) for img in imgs]
    # 2️⃣ 标签转为Tensor
    # 先转为numpy数组(uint8)，再转为Tensor
    # unsqueeze(0)增加通道维度 -> [1,H,W]
    labels = [torch.from_numpy(np.array(img, np.uint8)).unsqueeze(dim=0)
              for img in labels]
    # 3️⃣ 图像归一化到[-1,1]
    # (x - 0.5)/0.5
    imgs = [TF.normalize(img, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            for img in imgs]
    return imgs, labels


class CDDataAugmentation:
    """
    变化检测（Change Detection）数据增强类

    支持：
        - 随机水平翻转
        - 随机垂直翻转
        - 随机旋转（90°倍数）
        - 随机裁剪
        - 随机缩放+裁剪
        - 随机模糊
    """
    def __init__(
            self,
            img_size,
            with_random_hflip=False,
            with_random_vflip=False,
            with_random_rot=False,
            with_random_crop=False,
            with_scale_random_crop=False,
            with_random_blur=False,
    ):
        self.img_size = img_size
        if self.img_size is None:
            self.img_size_dynamic = True
        else:
            self.img_size_dynamic = False
        self.with_random_hflip = with_random_hflip
        self.with_random_vflip = with_random_vflip
        self.with_random_rot = with_random_rot
        self.with_random_crop = with_random_crop
        self.with_scale_random_crop = with_scale_random_crop
        self.with_random_blur = with_random_blur

    def transform(self, imgs, labels, to_tensor=True):
        """
        数据增强主函数
        :param imgs: [ndarray,]
        :param labels: [ndarray,]
        :return: [ndarray,],[ndarray,]
        """
        # resize image and covert to tensor
        imgs = [TF.to_pil_image(img) for img in imgs]
        if self.img_size is None:
            self.img_size = None

        if not self.img_size_dynamic:
            if imgs[0].size != (self.img_size, self.img_size):
                imgs = [TF.resize(img, [self.img_size, self.img_size], interpolation=3) for img in imgs]
        else:
            self.img_size = imgs[0].size[0]

        labels = [TF.to_pil_image(img) for img in labels]
        if len(labels) != 0:
            if labels[0].size != (self.img_size, self.img_size):
                labels = [TF.resize(img, [self.img_size, self.img_size], interpolation=0) for img in labels]

        random_base = 0.5
        if self.with_random_hflip and random.random() > 0.5:
            imgs = [TF.hflip(img) for img in imgs]
            labels = [TF.hflip(img) for img in labels]

        if self.with_random_vflip and random.random() > 0.5:
            imgs = [TF.vflip(img) for img in imgs]
            labels = [TF.vflip(img) for img in labels]

        if self.with_random_rot and random.random() > random_base:
            angles = [90, 180, 270]
            index = random.randint(0, 2)
            angle = angles[index]
            imgs = [TF.rotate(img, angle) for img in imgs]
            labels = [TF.rotate(img, angle) for img in labels]

        if self.with_random_crop and random.random() > 0:
            i, j, h, w = transforms.RandomResizedCrop(size=self.img_size). \
                get_params(img=imgs[0], scale=(0.8, 1.0), ratio=(1, 1))

            imgs = [TF.resized_crop(img, i, j, h, w,
                                    size=(self.img_size, self.img_size),
                                    interpolation=Image.CUBIC) for img in imgs]

            labels = [TF.resized_crop(img, i, j, h, w,
                                      size=(self.img_size, self.img_size),
                                      interpolation=Image.NEAREST) for img in labels]

        if self.with_scale_random_crop:
            # rescale
            scale_range = [1, 1.2]
            target_scale = scale_range[0] + random.random() * (scale_range[1] - scale_range[0])    # 1.124

            imgs = [pil_rescale(img, target_scale, order=3) for img in imgs]        # 将image按照target_scale倍放大
            labels = [pil_rescale(img, target_scale, order=0) for img in labels]    # 将label按照target_scale倍放大
            # crop
            imgsize = imgs[0].size        # (288, 288)
            box = get_random_crop_box(imgsize=imgsize, cropsize=self.img_size)      # box = (0, 256, 0, 256, 10, 266, 1, 257)
            imgs = [pil_crop(img, box, cropsize=self.img_size, default_value=0) for img in imgs]
            labels = [pil_crop(img, box, cropsize=self.img_size, default_value=255) for img in labels]

        if self.with_random_blur and random.random() > 0:
            radius = random.random()
            imgs = [img.filter(ImageFilter.GaussianBlur(radius=radius)) for img in imgs]

        if to_tensor:
            # to tensor
            imgs = [TF.to_tensor(img) for img in imgs]
            labels = [torch.from_numpy(np.array(img, np.uint8)).unsqueeze(dim=0) for img in labels]

            imgs = [TF.normalize(img, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) for img in imgs]

        return imgs, labels


def pil_crop(image, box, cropsize, default_value):
    """
    在指定box区域裁剪图像
    如果裁剪区域超出原图，用default_value填充
    """
    assert isinstance(image, Image.Image)
    img = np.array(image)

    if len(img.shape) == 3:
        cont = np.ones((cropsize, cropsize, img.shape[2]), img.dtype) * default_value
    else:
        cont = np.ones((cropsize, cropsize), img.dtype) * default_value
    cont[box[0]:box[1], box[2]:box[3]] = img[box[4]:box[5], box[6]:box[7]]

    return Image.fromarray(cont)


def get_random_crop_box(imgsize, cropsize):
    """
    随机生成裁剪box

    返回：
        (cont_top, cont_bottom,
         cont_left, cont_right,
         img_top, img_bottom,
         img_left, img_right)
    """
    h, w = imgsize            # (288, 288)
    ch = min(cropsize, h)     # 256
    cw = min(cropsize, w)     # 256

    w_space = w - cropsize    # 32
    h_space = h - cropsize    # 32

    if w_space > 0:
        cont_left = 0
        img_left = random.randrange(w_space + 1)
    else:
        cont_left = random.randrange(-w_space + 1)
        img_left = 0

    if h_space > 0:
        cont_top = 0
        img_top = random.randrange(h_space + 1)
    else:
        cont_top = random.randrange(-h_space + 1)
        img_top = 0

    return cont_top, cont_top + ch, cont_left, cont_left + cw, img_top, img_top + ch, img_left, img_left + cw


def pil_rescale(img, scale, order):
    """
    按比例缩放PIL图像
    order=3 -> 双三次插值
    order=0 -> 最近邻插值
    """
    assert isinstance(img, Image.Image)
    height, width = img.size      # height = 256, width = 256
    target_size = (int(np.round(height * scale)), int(np.round(width * scale)))    # height = 288, width = 288
    return pil_resize(img, target_size, order)


def pil_resize(img, size, order):
    """
    resize封装函数
    """
    assert isinstance(img, Image.Image)
    if size[0] == img.size[0] and size[1] == img.size[1]:
        return img
    if order == 3:
        resample = Image.BICUBIC   # 3
    elif order == 0:
        resample = Image.NEAREST  # 0
    return img.resize(size[::-1], resample)
