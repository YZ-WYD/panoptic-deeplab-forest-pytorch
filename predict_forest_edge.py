import os
import glob
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import warnings
import rasterio  # 必须安装: pip install rasterio

# 忽略警告
warnings.filterwarnings("ignore")

# 引入你的模型定义
from modeling.panoptic_deeplab_edge import PanopticDeepLab


# ==================================================================
# 👇👇👇 用户配置区域 👇👇👇
# ==================================================================
class Config:
    # 1. 你的 TIF 图片文件夹路径
    INPUT_DIR = r"D:\yz\1_yz\panoptic-deeplab-pytorch-master-forest\panoptic-deeplab-pytorch-master\datasets\forest_nanning\images\val"

    # 2. 结果保存路径
    OUTPUT_DIR = "datasets/forest_nanning/test_edge"

    # 3. 训练好的权重文件路径
    # 请确保这里指向的是你新训练的、包含 Edge 分支的权重
    CHECKPOINT_PATH = "forest_nanning_edge/edge_experiment_v1/model_best.pth.tar"

    # 4. 其他参数
    BACKBONE = "resnet_3stage"
    IN_CHANNELS = 4  # 4波段
    NUM_CLASSES = 7  # 7分类
    CENTER_THRESHOLD = 0.1  # 实例中心阈值
    GPU_ID = "0"


# ==================================================================

# 语义类别颜色表 (RGB)
COLOR_MAP = {
    0: [144, 238, 144],  # Vegetation (浅绿)
    1: [128, 128, 128],  # Bare (灰)
    2: [255, 255, 255],  # Impervious (白)
    3: [220, 20, 60],  # Tree A (深红)
    4: [0, 0, 205],  # Tree B (深蓝)
    5: [255, 215, 0],  # Tree C (金黄)
    6: [138, 43, 226],  # Tree D (紫)
}
THINGS_IDS = [3, 4, 5, 6]  # 哪些 ID 是树实例


class ForestDemo:
    def __init__(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = Config.GPU_ID

        # 1. 构建模型
        print(f"=> 正在构建模型 ({Config.BACKBONE})...")
        self.model = PanopticDeepLab(
            num_classes=Config.NUM_CLASSES,
            backbone=Config.BACKBONE,
            output_stride=16,
            sync_bn=False,
            freeze_bn=False,
            in_channels=Config.IN_CHANNELS,
        )

        # 2. 加载权重
        if not os.path.isfile(Config.CHECKPOINT_PATH):
            raise RuntimeError(f"❌ 找不到权重文件: {Config.CHECKPOINT_PATH}")

        print(f"=> 正在加载权重: {Config.CHECKPOINT_PATH}")
        checkpoint = torch.load(Config.CHECKPOINT_PATH, map_location='cpu')
        state_dict = checkpoint['state_dict']
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.model.load_state_dict(new_state_dict)

        self.model = self.model.cuda()
        self.model.eval()

        self.transform = transforms.ToTensor()

    def run(self):
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

        image_paths = glob.glob(os.path.join(Config.INPUT_DIR, "*.tif"))
        if len(image_paths) == 0:
            print(f"❌ 在 {Config.INPUT_DIR} 下没有找到 .tif 图片！")
            return

        print(f"🚀 开始处理 {len(image_paths)} 张图片...")

        for img_path in tqdm(image_paths):
            fname = os.path.basename(img_path)

            # --- A. 读取原始数据 (使用 rasterio) ---
            try:
                with rasterio.open(img_path) as src:
                    # rasterio 读出来是 (Channel, Height, Width) -> (4, H, W)
                    # 我们需要转成 (Height, Width, Channel) -> (H, W, 4) 方便后续处理
                    img_numpy = src.read().transpose(1, 2, 0)

                # 确保是 float32
                img_numpy = img_numpy.astype(np.float32)

            except Exception as e:
                print(f"读取异常 {fname}: {e}")
                continue

            # --- B. 预处理 (保持你的原始逻辑) ---
            # 训练代码: img.astype(np.float32) / 2.0
            img_norm = img_numpy / 2.0  # 归一化到 0-1

            # 转 Tensor
            # input_tensor 形状: [1, 4, H, W]
            input_tensor = self.transform(img_norm).unsqueeze(0).float().cuda()

            # --- C. 模型推理 (关键修正点) ---
            with torch.no_grad():
                # 🔥 修改点：这里必须能够接收 5 个返回值
                # 新模型返回：semantic, center, x_off, y_off, edge
                output_tuple = self.model(input_tensor)

                if len(output_tuple) == 5:
                    semantic_pred, center_pred, x_off, y_off, edge_pred = output_tuple
                else:
                    # 如果万一用了旧权重，只返回4个，做个兼容
                    semantic_pred, center_pred, x_off, y_off = output_tuple
                    edge_pred = None

            sem = torch.argmax(semantic_pred[0], dim=0)
            cen = center_pred[0, 0]
            x_reg = x_off[0, 0]
            y_reg = y_off[0, 0]

            # 获取实例 ID (调用下面的 get_instances)
            instances = self.get_instances(sem, cen, x_reg, y_reg,
                                           center_threshold=Config.CENTER_THRESHOLD)

            # --- D. 可视化预测结果 (Result) ---
            vis_result = self.visualize_prediction_only(img_numpy.shape, sem.cpu().numpy(), instances.cpu().numpy())
            save_name_pred = os.path.join(Config.OUTPUT_DIR, fname.replace(".tif", "_pred.png"))
            Image.fromarray(vis_result).save(save_name_pred)

            # --- E. (可选) 保存边缘预测图用于Debug ---
            if edge_pred is not None:
                # 边缘图是 (1, 1, H, W)，取出来变成 (H, W)
                edge_vis = edge_pred[0, 0].cpu().numpy()
                # 归一化到 0-255 用于显示
                edge_vis = (edge_vis - edge_vis.min()) / (edge_vis.max() - edge_vis.min() + 1e-5) * 255
                edge_vis = edge_vis.astype(np.uint8)
                save_name_edge = os.path.join(Config.OUTPUT_DIR, fname.replace(".tif", "_edge_debug.png"))
                Image.fromarray(edge_vis).save(save_name_edge)

            # --- F. 可视化原图 (Debug Input) ---
            try:
                # 取 RGB (前3个波段)
                if img_numpy.shape[2] >= 3:
                    rgb_vis = img_numpy[:, :, :3]
                else:
                    rgb_vis = cv2.cvtColor(img_numpy, cv2.COLOR_GRAY2RGB)

                # 简单的线性拉伸到 0-255 显示
                vis_input = rgb_vis.copy()
                if vis_input.max() > vis_input.min():
                    vis_input = (vis_input - vis_input.min()) / (vis_input.max() - vis_input.min()) * 255.0
                else:
                    vis_input = vis_input * 127.5

                vis_input = np.clip(vis_input, 0, 255).astype(np.uint8)
                save_name_input = os.path.join(Config.OUTPUT_DIR, fname.replace(".tif", "_input.png"))
                Image.fromarray(vis_input).save(save_name_input)
            except Exception as e:
                print(f"原图保存失败: {e}")

        print(f"✅ 处理完成！请检查: {Config.OUTPUT_DIR}")

    def visualize_prediction_only(self, shape, semantic, instances):
        """
        绘制：黑色背景 + 语义颜色填充 + 白色实例轮廓
        """
        H, W = shape[:2]
        vis_img = np.zeros((H, W, 3), dtype=np.uint8)

        # 1. 填充语义颜色
        for cat_id, color in COLOR_MAP.items():
            mask = (semantic == cat_id)
            if np.sum(mask) > 0:
                vis_img[mask] = color

        # 2. 绘制白色实例轮廓
        vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
        unique_ins = np.unique(instances)

        for ins_id in unique_ins:
            if ins_id == 0: continue

            ins_mask = (instances == ins_id).astype(np.uint8)
            contours, _ = cv2.findContours(ins_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_img_bgr, contours, -1, (255, 255, 255), 1)

        return cv2.cvtColor(vis_img_bgr, cv2.COLOR_BGR2RGB)

    def get_instances(self, semantic, center, x_offset, y_offset, center_threshold=0.1, nms_kernel=7):
        # 保持你原始的代码，不做任何修改
        mask = torch.zeros_like(semantic)
        for num in THINGS_IDS:
            mask = torch.where(semantic == num, semantic, mask)

        center = center * (mask > 0).float()

        centers_max = F.max_pool2d(center.unsqueeze(0).unsqueeze(0),
                                   kernel_size=nms_kernel, stride=1, padding=nms_kernel // 2).squeeze()
        centers_select = (center == centers_max) & (center > center_threshold)

        h, w = x_offset.shape
        gridy, gridx = torch.meshgrid(torch.arange(h), torch.arange(w))

        # 保持你的原始写法 (硬编码 cuda)
        gridx = gridx.cuda().float();
        gridy = gridy.cuda().float()

        offset_x = gridx + x_offset
        offset_y = gridy + y_offset

        center_points = centers_select.nonzero()
        if center_points.shape[0] < 1:
            return torch.zeros_like(semantic).float()

        cp_y = center_points[:, 0].unsqueeze(-1).unsqueeze(-1).float()
        cp_x = center_points[:, 1].unsqueeze(-1).unsqueeze(-1).float()

        dist = (cp_x - offset_x) ** 2 + (cp_y - offset_y) ** 2
        instance_ids = torch.argmin(dist, dim=0) + 1

        return torch.where((mask > 0), instance_ids.float(), torch.zeros_like(instance_ids).float())


if __name__ == "__main__":
    demo = ForestDemo()
    demo.run()