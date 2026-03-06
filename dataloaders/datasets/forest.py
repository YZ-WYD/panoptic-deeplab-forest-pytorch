import os
import json
import torch
import numpy as np
import rasterio
import cv2
from torch.utils.data import Dataset
from PIL import Image


class ForestPanoptic(Dataset):
    """
    Forest Dataset for Panoptic Segmentation (RGBN 4-channel support)
    """
    NUM_CLASSES = 7

    def __init__(self, args, base_dir=None, split="train"):
        super().__init__()
        self.args = args
        self.split = split

        # 1. 自动获取路径
        if base_dir is None:
            from mypath import Path
            base_dir = Path.db_root_dir("forest")

        self._base_dir = base_dir
        self._image_dir = os.path.join(self._base_dir, 'images', split)
        self._cat_dir = os.path.join(self._base_dir, 'annotations', split)

        # 2. 读取文件列表
        list_file = os.path.join(self._base_dir, 'list', split + '.txt')
        if not os.path.exists(list_file):
            raise FileNotFoundError(f"Could not find list file: {list_file}")

        with open(list_file, 'r') as f:
            self.im_ids = [line.strip() for line in f]

        print(f"Loaded {len(self.im_ids)} images for {split} set.")

        # 3. 定义训练参数
        # 这里的 crop_size 对应你在 train_panoptic_edge.py 或命令行里设定的 --crop-size
        # 如果 args 里没有 crop_size，默认给个 513
        self.crop_size = getattr(args, 'crop_size', 512)
        self.base_size = getattr(args, 'base_size', 512)  # 缩放基准

    def __len__(self):
        return len(self.im_ids)

    def __getitem__(self, index):
        # 1. 读取原始数据 (Raw Data)
        sample = self._make_img_gt_point_pair(index)

        # 2. 根据阶段应用变换 (Transforms)
        if self.split == "train":
            sample = self.transform_tr(sample)
        else:
            sample = self.transform_val(sample)

        return sample

    def _make_img_gt_point_pair(self, index):
        _img_name = self.im_ids[index]

        # --- A. 读取影像 (支持 4 波段) ---
        img_path = os.path.join(self._image_dir, _img_name + ".tif")
        with rasterio.open(img_path) as src:
            # rasterio读出来是 (Channel, Height, Width)，转为 (H, W, C)
            img = src.read().transpose(1, 2, 0)

        # 兼容性处理：如果命令行指定 --in-channels 3，强制截取前3波段
        if self.args.in_channels == 3 and img.shape[2] >= 3:
            img = img[:, :, :3]

        # --- B. 读取 Label (语义+实例ID) ---
        lbl_path = os.path.join(self._cat_dir, _img_name + "_labelIds.png")
        # Label 是单通道 PNG
        _target = np.array(Image.open(lbl_path), dtype=np.int32)

        # --- C. 生成 Center 和 Regression (核心逻辑) ---
        h, w = _target.shape
        center_map = np.zeros((h, w), dtype=np.float32)
        x_reg_map = np.zeros((h, w), dtype=np.float32)
        y_reg_map = np.zeros((h, w), dtype=np.float32)

        # 读取原始 JSON 获取精确的实例形状
        json_path = os.path.join(self._cat_dir, _img_name + ".json")

        # 高斯核大小 (决定热力图斑点的大小)
        sigma = 8.0

        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for shape in data.get('shapes', []):
                label_name = shape['label'].lower()

                # 判断是否为实例 (a, b, c, d 开头)
                is_thing = False
                if label_name.startswith(('a', 'b', 'c', 'd')):
                    is_thing = True

                if is_thing:
                    points = np.array(shape['points'], dtype=np.int32)

                    # 1. 生成该实例的二值 Mask
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, [points], 1)

                    # 2. 计算质心 (Center of Mass)
                    M = cv2.moments(points)
                    if M["m00"] != 0:
                        cX = M["m10"] / M["m00"]
                        cY = M["m01"] / M["m00"]
                    else:
                        continue  # 面积极小，跳过

                    # 3. 仅在 Mask 区域内计算高斯和回归 (加速计算)
                    y_grid, x_grid = np.where(mask == 1)

                    # 高斯公式
                    gauss = np.exp(-((x_grid - cX) ** 2 + (y_grid - cY) ** 2) / (2 * sigma ** 2))
                    center_map[mask == 1] = np.maximum(center_map[mask == 1], gauss)

                    # 回归偏移量 (Center - Current)
                    x_reg_map[mask == 1] = cX - x_grid
                    y_reg_map[mask == 1] = cY - y_grid

        # 打包成字典
        return {
            'image': img,
            'label': _target,
            'center': center_map,
            'x_reg': x_reg_map,
            'y_reg': y_reg_map
        }

    def transform_tr(self, sample):
        """
        训练集数据增强 (针对 Numpy 数组 - 4波段专用版)
        包含：随机亮度、高斯噪声、随机翻转、随机裁剪/填充、归一化、转 Tensor
        """
        img = sample['image']
        lbl = sample['label']
        cent = sample['center']
        x_reg = sample['x_reg']
        y_reg = sample['y_reg']

        # --- 新增增强 1: Random Brightness (随机亮度) ---
        # 逻辑：随机乘以 0.8 到 1.2 之间的系数
        if np.random.rand() < 0.5:
            # 生成一个亮度系数
            brightness_factor = np.random.uniform(0.8, 1.2)
            img = img * brightness_factor
            # 截断一下，防止像素值溢出太离谱 (假设原始范围是 0-2)
            img = np.clip(img, 0, 2.0)

        # --- 新增增强 2: Gaussian Noise (高斯噪声) ---
        # 逻辑：叠加轻微的随机噪声
        if np.random.rand() < 0.3:  # 30% 的概率加噪
            # 生成噪声：均值0，标准差0.02 (根据你的数据范围0-2调整)
            noise = np.random.normal(0, 0.02, img.shape)
            img = img + noise
            img = np.clip(img, 0, 2.0)

        # --- 原有增强 3: Random Horizontal Flip (随机水平翻转) ---
        if np.random.rand() < 0.5:
            # 关键修改：加上 .copy() 以消除负步长
            img = np.fliplr(img).copy()
            lbl = np.fliplr(lbl).copy()
            cent = np.fliplr(cent).copy()
            x_reg = np.fliplr(x_reg).copy()
            y_reg = np.fliplr(y_reg).copy()

            x_reg = -x_reg  # 翻转后 X 偏移量取反

        # --- 原有增强 4: Random Crop / Pad (随机裁剪或填充) ---
        h, w = img.shape[:2]
        crop_h, crop_w = self.crop_size, self.crop_size

        # 填充 (Pad) 如果图片小于目标尺寸
        pad_h = max(0, crop_h - h)
        pad_w = max(0, crop_w - w)
        if pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
            lbl = np.pad(lbl, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=255)
            cent = np.pad(cent, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            x_reg = np.pad(x_reg, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            y_reg = np.pad(y_reg, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)

        # 裁剪 (Crop)
        h_new, w_new = img.shape[:2]
        if h_new > crop_h or w_new > crop_w:
            start_h = np.random.randint(0, h_new - crop_h + 1) if h_new > crop_h else 0
            start_w = np.random.randint(0, w_new - crop_w + 1) if w_new > crop_w else 0
            end_h = start_h + crop_h
            end_w = start_w + crop_w

            img = img[start_h:end_h, start_w:end_w, :]
            lbl = lbl[start_h:end_h, start_w:end_w]
            cent = cent[start_h:end_h, start_w:end_w]
            x_reg = x_reg[start_h:end_h, start_w:end_w]
            y_reg = y_reg[start_h:end_h, start_w:end_w]

        # --- 5. Normalize & ToTensor ---
        # 归一化：将 0-2 映射到 0-1 (如果你的数据真的是0-2分布)
        img = img.astype(np.float32) / 2.0

        img = torch.from_numpy(img).permute(2, 0, 1).float()
        lbl = torch.from_numpy(lbl).long()
        cent = torch.from_numpy(cent).float().unsqueeze(0)
        x_reg = torch.from_numpy(x_reg).float().unsqueeze(0)
        y_reg = torch.from_numpy(y_reg).float().unsqueeze(0)

        return {'image': img, 'label': lbl, 'center': cent, 'x_reg': x_reg, 'y_reg': y_reg}

    def transform_val(self, sample):
        """
        验证集处理 (只有归一化和转Tensor，不裁剪不翻转)
        """
        img = sample['image']
        lbl = sample['label']
        cent = sample['center']
        x_reg = sample['x_reg']
        y_reg = sample['y_reg']

        # Normalize
        img = img.astype(np.float32) / 2.0

        # ToTensor
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        lbl = torch.from_numpy(lbl).long()
        cent = torch.from_numpy(cent).float().unsqueeze(0)
        x_reg = torch.from_numpy(x_reg).float().unsqueeze(0)
        y_reg = torch.from_numpy(y_reg).float().unsqueeze(0)

        return {'image': img, 'label': lbl, 'center': cent, 'x_reg': x_reg, 'y_reg': y_reg}