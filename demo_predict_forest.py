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
import rasterio

warnings.filterwarnings("ignore")
from modeling.panoptic_deeplab import PanopticDeepLab


class Config:
    INPUT_DIR = r"D:\yz\1_yz\panoptic-deeplab-pytorch-master-forest\panoptic-deeplab-pytorch-master\datasets\forest_nanning\all_images"
    OUTPUT_DIR = r"results\all"  # 输出文件夹不同，方便区分
    CHECKPOINT_PATH = r"run\forest\panoptic-deeplab-resnet_3stage\model_best.pth.tar"  # 假设这是你的 Baseline 权重
    BACKBONE = "resnet_3stage"
    IN_CHANNELS = 4
    NUM_CLASSES = 7
    CENTER_THRESHOLD = 0.1
    GPU_ID = "0"


COLOR_MAP = {
    0: [144, 238, 144], 1: [128, 128, 128], 2: [255, 255, 255],
    3: [220, 20, 60], 4: [0, 0, 205], 5: [255, 215, 0], 6: [138, 43, 226],
}
THINGS_IDS = [3, 4, 5, 6]


class ForestDemo:
    def __init__(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = Config.GPU_ID
        print(f"=> 构建原版模型 ({Config.BACKBONE})...")
        self.model = PanopticDeepLab(
            num_classes=Config.NUM_CLASSES,
            backbone=Config.BACKBONE,
            output_stride=16,
            sync_bn=False,
            freeze_bn=False,
            in_channels=Config.IN_CHANNELS,
        )
        if not os.path.isfile(Config.CHECKPOINT_PATH):
            raise RuntimeError(f"❌ 找不到权重: {Config.CHECKPOINT_PATH}")
        print(f"=> 加载权重: {Config.CHECKPOINT_PATH}")
        checkpoint = torch.load(Config.CHECKPOINT_PATH, map_location='cpu')
        state_dict = checkpoint['state_dict']
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.model.load_state_dict(new_state_dict)
        self.model = self.model.cuda().eval()
        self.transform = transforms.ToTensor()

    def run(self):
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        image_paths = glob.glob(os.path.join(Config.INPUT_DIR, "*.tif"))
        for img_path in tqdm(image_paths):
            fname = os.path.basename(img_path)
            try:
                with rasterio.open(img_path) as src:
                    img_numpy = src.read().transpose(1, 2, 0).astype(np.float32)
                img_norm = img_numpy / 2.0
                input_tensor = self.transform(img_norm).unsqueeze(0).float().cuda()

                with torch.no_grad():
                    # 原版模型只有4个输出
                    semantic_pred, center_pred, x_off, y_off = self.model(input_tensor)

                sem = torch.argmax(semantic_pred[0], dim=0)
                cen = center_pred[0, 0]
                x_reg = x_off[0, 0]
                y_reg = y_off[0, 0]
                instances = self.get_instances(sem, cen, x_reg, y_reg, center_threshold=Config.CENTER_THRESHOLD)

                vis_result = self.visualize_prediction_only(img_numpy.shape, sem.cpu().numpy(), instances.cpu().numpy())
                save_name = os.path.join(Config.OUTPUT_DIR, fname.replace(".tif", "_pred.png"))
                Image.fromarray(vis_result).save(save_name)
            except Exception as e:
                print(e)
                continue
        print(f"✅ Baseline 处理完成: {Config.OUTPUT_DIR}")

    def visualize_prediction_only(self, shape, semantic, instances):
        H, W = shape[:2]
        vis_img = np.zeros((H, W, 3), dtype=np.uint8)
        for cat_id, color in COLOR_MAP.items():
            mask = (semantic == cat_id)
            if np.sum(mask) > 0: vis_img[mask] = color
        vis_img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
        unique_ins = np.unique(instances)
        for ins_id in unique_ins:
            if ins_id == 0: continue
            ins_mask = (instances == ins_id).astype(np.uint8)
            contours, _ = cv2.findContours(ins_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_img_bgr, contours, -1, (255, 255, 255), 1)
        return cv2.cvtColor(vis_img_bgr, cv2.COLOR_BGR2RGB)

    def get_instances(self, semantic, center, x_offset, y_offset, center_threshold=0.1, nms_kernel=7):
        mask = torch.zeros_like(semantic)
        for num in THINGS_IDS: mask = torch.where(semantic == num, semantic, mask)
        center = center * (mask > 0).float()
        centers_max = F.max_pool2d(center.unsqueeze(0).unsqueeze(0), kernel_size=nms_kernel, stride=1,
                                   padding=nms_kernel // 2).squeeze()
        centers_select = (center == centers_max) & (center > center_threshold)
        h, w = x_offset.shape
        gridy, gridx = torch.meshgrid(torch.arange(h), torch.arange(w))
        gridx = gridx.cuda().float();
        gridy = gridy.cuda().float()
        offset_x = gridx + x_offset
        offset_y = gridy + y_offset
        center_points = centers_select.nonzero()
        if center_points.shape[0] < 1: return torch.zeros_like(semantic).float()
        cp_y = center_points[:, 0].unsqueeze(-1).unsqueeze(-1).float()
        cp_x = center_points[:, 1].unsqueeze(-1).unsqueeze(-1).float()
        dist = (cp_x - offset_x) ** 2 + (cp_y - offset_y) ** 2
        instance_ids = torch.argmin(dist, dim=0) + 1
        return torch.where((mask > 0), instance_ids.float(), torch.zeros_like(instance_ids).float())


if __name__ == "__main__":
    demo = ForestDemo()
    demo.run()