import argparse
import os
import time

import numpy as np
import PIL.Image as Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataloaders import make_data_loader
from modeling.panoptic_deeplab_edge import PanopticDeepLab
from modeling.sync_batchnorm.replicate import patch_replication_callback


class Tester(object):
    NUM_CLASSES = 7

    def __init__(self, args):
        self.args = args

        # Define Dataloader
        kwargs = {"num_workers": args.workers, "pin_memory": True}
        (
            self.train_loader,
            self.val_loader,
            self.test_loader,
            self.nclass,
        ) = make_data_loader(args, **kwargs)

        # Define network
        model = PanopticDeepLab(
            num_classes=self.NUM_CLASSES,
            backbone=args.backbone,
            output_stride=args.out_stride,
            sync_bn=args.sync_bn,
            freeze_bn=args.freeze_bn,
            in_channels=args.in_channels,
        )

        self.model = model

        # Using cuda
        if args.cuda:
            self.model = torch.nn.DataParallel(
                self.model, device_ids=self.args.gpu_ids
            )
            patch_replication_callback(self.model)
            self.model = self.model.cuda()

        # Resuming checkpoint
        if not os.path.isfile(args.resume):
            raise RuntimeError(
                "=> no checkpoint/model found at '{}'".format(args.resume)
            )
        checkpoint = torch.load(args.resume)
        if args.cuda:
            self.model.module.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint["state_dict"])
        print(
            "=> loaded checkpoint '{}' (epoch {})".format(
                args.resume, checkpoint["epoch"]
            )
        )

        # 类别定义
        # 0:Vegetation, 1:Bare, 2:Impervious (Stuff - 背景)
        # 3:Tree A, 4:Tree B, 5:Tree C, 6:Tree D (Things - 实例)
        self.things_category = [3, 4, 5, 6]

        # === 颜色表定义 (基准色) ===
        # 建议使用对比度高的颜色
        self.color_map = {
            0: [144, 238, 144],  # Vegetation (浅绿)
            1: [128, 128, 128],  # Bare (灰)
            2: [255, 255, 255],  # Impervious (白)
            3: [220, 20, 60],  # Tree A (深红 / Crimson)
            4: [0, 0, 205],  # Tree B (中蓝 / MediumBlue)
            5: [255, 215, 0],  # Tree C (金黄 / Gold)
            6: [138, 43, 226],  # Tree D (紫罗兰 / BlueViolet)
        }

    def generate_panoptic_vis(self, semantic, instances):
        """
        生成全景分割图：同类树种同一色系，不同实例不同深浅
        """
        H, W = semantic.shape
        pan_vis = np.zeros((H, W, 3), dtype=np.float32)  # 先用 float 计算亮度

        # 1. 填充背景 (Stuff)
        for cat_id in range(self.NUM_CLASSES):
            if cat_id not in self.things_category:
                mask = (semantic == cat_id)
                if np.sum(mask) > 0:
                    pan_vis[mask] = self.color_map[cat_id]

        # 2. 填充前景实例 (Things)
        unique_instances = np.unique(instances)

        for ins_id in unique_instances:
            if ins_id == 0: continue  # 背景ID跳过

            # 获取该实例的 Mask
            ins_mask = (instances == ins_id)

            # 获取该实例对应的语义类别 (Semantic ID)
            # 通过投票机制：该实例区域内出现最多的语义标签即为该实例的类别
            # (通常 semantic 和 instance 是一一对应的，但预测结果可能有噪点)
            masked_semantic = semantic[ins_mask]
            if len(masked_semantic) == 0: continue

            # 找到出现次数最多的类别
            sem_id = np.bincount(masked_semantic).argmax()

            # 获取基准颜色
            base_color = np.array(self.color_map.get(sem_id, [0, 0, 0]), dtype=np.float32)

            # === 核心修改：基于实例ID生成亮度因子 ===
            # 使用哈希或者随机种子，确保同一 ID 永远生成同一个亮度
            np.random.seed(int(ins_id))

            # 生成一个 0.6 ~ 1.2 之间的亮度系数
            # < 1 变暗， > 1 变亮
            brightness_factor = np.random.uniform(0.6, 1.2)

            # 计算最终颜色并截断到 0-255
            final_color = np.clip(base_color * brightness_factor, 0, 255)

            pan_vis[ins_mask] = final_color

        return pan_vis.astype(np.uint8)

    def test_and_save(self):
        """Test panoptic segmentation model and save images"""
        self.model.eval()

        # 使用 val_loader 进行推理
        data_loader = self.val_loader
        tbar = tqdm(data_loader, desc="\r")

        # 结果保存路径
        save_dir = os.path.join("results", "forest_prediction")
        os.makedirs(save_dir, exist_ok=True)
        print(f"Results will be saved to: {save_dir}")

        for i, sample in enumerate(tbar):
            image = sample["image"]
            # 简单命名
            filename = f"pred_{i:04d}.png"

            if self.args.cuda:
                image = image.cuda()

            with torch.no_grad():
                try:
                    output = self.model(image)
                except ValueError as identifier:
                    print("Error: ", identifier)
                    continue

            (semantic_pred, center_pred, x_offset_pred, y_offset_pred) = output

            # 1. 语义分割结果 [H, W]
            semantic_pred = torch.argmax(semantic_pred, dim=1)
            sem = semantic_pred[0]

            # 2. 实例分割计算参数
            cen = center_pred[0, 0]
            x_off = x_offset_pred[0, 0]
            y_off = y_offset_pred[0, 0]

            # 3. 计算实例 IDs
            instances = self.get_instances(sem, cen, x_off, y_off)

            # 转 Numpy
            sem_numpy = sem.cpu().numpy().astype(np.uint8)
            ins_numpy = instances.cpu().numpy().astype(np.int32)

            # === 保存 1: 语义图 (Label IDs) ===
            sem_vis = np.zeros((sem_numpy.shape[0], sem_numpy.shape[1], 3), dtype=np.uint8)
            for cat_id, color in self.color_map.items():
                sem_vis[sem_numpy == cat_id] = color
            Image.fromarray(sem_vis).save(os.path.join(save_dir, f"sem_{filename}"))

            # === 保存 2: 实例图 (Instance IDs - 仅供调试) ===
            # 简单可视化，不同 ID 不同灰度
            ins_vis = (ins_numpy * 20 * (ins_numpy > 0)).astype(np.uint8)
            Image.fromarray(ins_vis).save(os.path.join(save_dir, f"ins_{filename}"))

            # === 保存 3: 全景图 (Panoptic - 最终成果) ===
            pan_numpy = self.generate_panoptic_vis(sem_numpy, ins_numpy)
            Image.fromarray(pan_numpy).save(os.path.join(save_dir, f"pan_{filename}"))

    def get_instances(
            self,
            semantic_labels,
            center,
            x_offset,
            y_offset,
            center_threshold=0.1,  # 阈值
            nms_kernel=7,  # NMS 窗口大小
    ):
        mask = torch.zeros_like(semantic_labels)
        for num in self.things_category:
            mask = torch.where(semantic_labels == num, semantic_labels, mask)

        # 过滤掉非 Things 区域
        center = center * (mask > 0).float()

        # 1. Max Pooling NMS 寻找峰值点
        centers_max = F.max_pool2d(center.unsqueeze(0).unsqueeze(0),
                                   kernel_size=nms_kernel, stride=1, padding=nms_kernel // 2)
        centers_max = centers_max.squeeze()
        centers_select = (center == centers_max) & (center > center_threshold)

        # 2. 坐标回归
        h, w = x_offset.shape
        gridy, gridx = torch.meshgrid(torch.arange(h), torch.arange(w))
        gridx = gridx.cuda().float()
        gridy = gridy.cuda().float()

        offsetted_pixloc_x = gridx + x_offset
        offsetted_pixloc_y = gridy + y_offset

        # 找到所有中心点坐标
        center_points_indices = centers_select.nonzero()

        if center_points_indices.shape[0] < 1:
            return torch.zeros_like(semantic_labels).cuda()

        center_points_y = center_points_indices[:, 0].unsqueeze(-1).unsqueeze(-1).float()
        center_points_x = center_points_indices[:, 1].unsqueeze(-1).unsqueeze(-1).float()

        # 计算距离矩阵
        dist_x = (center_points_x - offsetted_pixloc_x) ** 2
        dist_y = (center_points_y - offsetted_pixloc_y) ** 2
        dist_sq = dist_x + dist_y

        # 归属聚类
        instance_ids_map = torch.argmin(dist_sq, dim=0) + 1

        # 只有前景区域才保留 ID
        final_instances = torch.where(
            (mask > 0),
            instance_ids_map.float(),
            torch.zeros_like(instance_ids_map).float()
        )

        return final_instances


def main():
    parser = argparse.ArgumentParser(
        description="PyTorch Panoptic Deeplab Inference"
    )

    # 默认参数设置 (Forest)
    parser.add_argument('--in-channels', type=int, default=4, help='input channels')
    parser.add_argument("--backbone", type=str, default="resnet_3stage")
    parser.add_argument("--dataset", type=str, default="forest")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--base-size", type=int, default=512)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--sync-bn", type=bool, default=False)
    parser.add_argument("--freeze-bn", type=bool, default=False)
    parser.add_argument("--gpu-ids", type=str, default="0")
    parser.add_argument("--resume", type=str, required=False, default="run/forest/panoptic-deeplab-resnet_3stage/model_best.pth.tar", help="checkpoint path")

    # 占位参数
    parser.add_argument("--out-stride", type=int, default=16)
    parser.add_argument("--task", type=str, default="panoptic")
    parser.add_argument("--use-sbd", action="store_true", default=False)
    parser.add_argument("--loss-type", type=str, default="ce")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--test-batch-size", type=int, default=1)
    parser.add_argument("--use-balanced-weights", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-scheduler", type=str, default="poly")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--nesterov", action="store_true", default=False)
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkname", type=str, default=None)
    parser.add_argument("--ft", action="store_true", default=False)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--no-val", action="store_true", default=False)

    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()

    if args.cuda:
        try:
            args.gpu_ids = [int(s) for s in args.gpu_ids.split(",")]
        except ValueError:
            raise ValueError("Argument --gpu_ids must be a comma-separated list of integers only")

    print(args)
    torch.manual_seed(args.seed)
    tester = Tester(args)
    tester.test_and_save()


if __name__ == "__main__":
    main()