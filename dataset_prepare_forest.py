import os
import json
import cv2
import numpy as np
import random
from tqdm import tqdm
from PIL import Image

# ================= 1. 配置区域 =================
# 原数据路径 (请确认这是你存放原始 TIF/JSON/Pred 的位置)
ROOT_DIR = "original_data"

# 语义结果的后缀
SEM_SUFFIX = "_pred"

# 输出数据集的根目录
OUT_ROOT = r"D:\yz\1_yz\mmdetection-main\mmdetection-main\dataset\forest_nanning1"

# 验证集数量
VAL_NUM = 5
RANDOM_SEED = 2026

# ================= 2. 类别与配色 (高对比度) =================
CATEGORIES = [
    # Stuff (背景)
    {"id": 0, "name": "vegetation", "isthing": 0, "color": [34, 139, 34]},  # 0号植被 (深绿)
    {"id": 1, "name": "bare", "isthing": 0, "color": [210, 180, 140]},  # 裸地 (沙黄)
    {"id": 2, "name": "impervious", "isthing": 0, "color": [112, 128, 144]},  # 不透水 (灰蓝)

    # Thing (实例 - 树)
    {"id": 3, "name": "tree_a", "isthing": 1, "color": [255, 50, 50]},  # Tree A (红)
    {"id": 4, "name": "tree_b", "isthing": 1, "color": [50, 50, 255]},  # Tree B (蓝)
    {"id": 5, "name": "tree_c", "isthing": 1, "color": [255, 255, 0]},  # Tree C (黄)
    {"id": 6, "name": "tree_d", "isthing": 1, "color": [255, 0, 255]},  # Tree D (紫)
]

# 语义分割图的值到全景类别ID的映射
SEMANTIC_MAPPING = {0: 0, 1: 0, 2: 1, 3: 2}

# 建立颜色查找表 (BGR格式，用于OpenCV绘图)
CAT_COLOR_MAP = {}
for cat in CATEGORIES:
    rgb = cat['color']
    CAT_COLOR_MAP[cat['id']] = [rgb[2], rgb[1], rgb[0]]  # RGB -> BGR


# ================= 3. 辅助函数 =================
def parse_instance_category(label_name):
    """根据 JSON 里的 label 解析出类别 ID"""
    name = label_name.strip().lower()
    if name.startswith('a'): return 3
    if name.startswith('b'): return 4
    if name.startswith('c'): return 5
    if name.startswith('d'): return 6
    return 3  # 默认 tree_a


def normalize_0to2_image_4band(img):
    """4波段影像归一化转 8bit"""
    if img is None: return None
    img_float = img.astype(np.float32)
    # 假设原数据在 0-255 范围内，或者这里根据你的数据特性调整
    # 你的数据如果本来就是 uint8 可以直接用，如果是 uint16 需要除以 256 或其他系数
    # 这里沿用你之前的逻辑：除以 2.0
    img_8bit = (img_float / 2.0) * 255.0
    return np.clip(img_8bit, 0, 255).astype(np.uint8)


def id2rgb(id_map):
    """将全景 ID 图转换为 RGB 图像保存 (PNG要求)"""
    id_map = id_map.astype(np.int32)
    rgb_map = np.zeros((id_map.shape[0], id_map.shape[1], 3), dtype=np.uint8)
    rgb_map[:, :, 0] = id_map % 256
    rgb_map[:, :, 1] = (id_map // 256) % 256
    rgb_map[:, :, 2] = (id_map // (256 * 256))
    return rgb_map


def save_vis_semantic(panoptic_map, out_path):
    """生成可视化的彩色图 (用于检查)"""
    h, w = panoptic_map.shape
    vis_img = np.zeros((h, w, 3), dtype=np.uint8)
    vis_img[:] = [0, 0, 0]  # 默认黑色

    for uid in np.unique(panoptic_map):
        # 注意：这里不再跳过 0，因为 0 是 Vegetation
        cat_id = uid if uid < 1000 else uid // 1000
        color = CAT_COLOR_MAP.get(cat_id, [255, 255, 255])

        mask = (panoptic_map == uid)
        vis_img[mask] = color

    cv2.imwrite(out_path, vis_img)


# ================= 4. 主流程 =================
def build_dataset():
    # 确保使用绝对路径，防止路径混乱
    abs_out_root = os.path.abspath(OUT_ROOT)

    # 创建目录结构
    for sub in ["train", "val"]:
        os.makedirs(os.path.join(abs_out_root, "images", sub), exist_ok=True)
        os.makedirs(os.path.join(abs_out_root, "panoptic_masks", sub), exist_ok=True)
        os.makedirs(os.path.join(abs_out_root, "visualize_check", sub), exist_ok=True)
    os.makedirs(os.path.join(abs_out_root, "annotations"), exist_ok=True)

    # 扫描所有 .tif 文件
    all_files = os.listdir(ROOT_DIR)
    # 排除掉预测结果图 (_pred.tif)，只留原图
    files = [f for f in all_files if f.endswith('.tif') and SEM_SUFFIX not in f]

    if not files:
        print(f"❌ 错误：在 {ROOT_DIR} 没找到 .tif 文件！请检查路径。")
        return

    # 随机打乱并划分
    random.seed(RANDOM_SEED)
    random.shuffle(files)

    val_files = files[:VAL_NUM]
    train_files = files[VAL_NUM:]

    print(f"🚀 开始生成数据集...")
    print(f"   - 训练集: {len(train_files)} 张")
    print(f"   - 验证集: {len(val_files)} 张")
    print(f"   - 输出目录: {abs_out_root}")

    def _process(file_list, subset):
        images_info = []
        annotations_info = []

        for fname in tqdm(file_list, desc=f"Processing {subset}"):
            fid = os.path.splitext(fname)[0]

            # --- 1. 处理影像 (Image) ---
            raw_path = os.path.join(ROOT_DIR, fname)
            img_raw = cv2.imread(raw_path, cv2.IMREAD_UNCHANGED)
            if img_raw is None:
                print(f"⚠️ 无法读取 {fname}，跳过")
                continue

            # 转 8bit 并保存
            img_4band = normalize_0to2_image_4band(img_raw)
            out_img_name = f"{fid}.tif"
            cv2.imwrite(os.path.join(abs_out_root, "images", subset, out_img_name), img_4band)
            h, w = img_4band.shape[:2]

            # --- 2. 生成全景标签 (Panoptic Mask) ---
            # 默认为 0 (Vegetation)，这很重要！
            panoptic_map = np.zeros((h, w), dtype=np.int32)

            # A. 叠加语义分割结果 (Stuff)
            sem_path = os.path.join(ROOT_DIR, f"{fid}{SEM_SUFFIX}.tif")
            if os.path.exists(sem_path):
                sem_mask = cv2.imread(sem_path, cv2.IMREAD_UNCHANGED)
                # 映射旧类别到新类别
                for old_cls, new_cls in SEMANTIC_MAPPING.items():
                    panoptic_map[sem_mask == old_cls] = new_cls

            # B. 叠加实例标注 (Thing)
            json_path = os.path.join(ROOT_DIR, f"{fid}.json")
            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        js = json.load(f)
                    iid = 1  # 实例ID计数器
                    for shape in js.get('shapes', []):
                        label_val = shape.get('label', '')
                        cid = parse_instance_category(label_val)
                        # 生成全景ID: 类别ID * 1000 + 实例序号
                        pid = cid * 1000 + iid

                        pts = np.array(shape['points'], dtype=np.int32)
                        cv2.fillPoly(panoptic_map, [pts], pid)
                        iid += 1
                except Exception as e:
                    print(f"⚠️ 解析 {fid}.json 出错: {e}")

            # --- 3. 保存掩膜文件 ---
            # 必须保存为 PNG 以支持 3通道 RGB 编码
            out_mask_name = f"{fid}.png"
            # 👇👇👇 【插入这一行】 👇👇👇
            print(f"👀 正在处理: {fid} -> 掩膜名字是: {out_mask_name}")
            # 👆👆👆 ----------------- 👆👆👆
            Image.fromarray(id2rgb(panoptic_map)).save(
                os.path.join(abs_out_root, "panoptic_masks", subset, out_mask_name)
            )

            # 保存可视化图 (用于人工检查)
            save_vis_semantic(
                panoptic_map,
                os.path.join(abs_out_root, "visualize_check", subset, f"{fid}_vis.png")
            )

            # --- 4. 生成 JSON 注释信息 ---
            segments = []
            for uid in np.unique(panoptic_map):
                # 0 是 Vegetation，也是有效类别，不要跳过！

                mask = (panoptic_map == uid)
                area = int(np.sum(mask))

                # 【关键修复】计算 bbox [x, y, w, h]
                y_indices, x_indices = np.where(mask)
                if len(x_indices) == 0 or len(y_indices) == 0: continue

                x_min, x_max = np.min(x_indices), np.max(x_indices)
                y_min, y_max = np.min(y_indices), np.max(y_indices)
                w_box = x_max - x_min + 1
                h_box = y_max - y_min + 1
                bbox = [int(x_min), int(y_min), int(w_box), int(h_box)]

                # 判断是 Thing 还是 Stuff
                is_thing = 1 if uid >= 1000 else 0
                cat_id = uid // 1000 if is_thing else uid

                segments.append({
                    "id": int(uid),
                    "category_id": int(cat_id),
                    "area": area,
                    "bbox": bbox,  # 必需字段
                    "iscrowd": 0,
                    "isthing": is_thing
                })

            images_info.append({
                "id": fid,
                "width": w,
                "height": h,
                "file_name": out_img_name
            })

            annotations_info.append({
                "image_id": fid,
                "file_name": out_mask_name,  # 这里必须对应 .png 文件名
                "segments_info": segments
            })

        # 写入总 JSON 文件
        out_json = os.path.join(abs_out_root, "annotations", f"panoptic_{subset}.json")
        with open(out_json, 'w') as f:
            json.dump({
                "images": images_info,
                "annotations": annotations_info,
                "categories": CATEGORIES
            }, f)

    _process(train_files, "train")
    _process(val_files, "val")
    print("\n✅ 数据集生成完毕！请去 visualize_check 文件夹检查图片。")
    print("🚀 然后运行 start_train.py 即可开始训练。")


if __name__ == "__main__":
    build_dataset()