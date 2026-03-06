import os
import json
import glob
from tqdm import tqdm
from collections import Counter

# ================= 配置区域 =================
# 指向你截图里那个装满 .json 和 .png 的文件夹
DATA_DIR = "datasets/forest_nanning/annotations/train"


# ============================================

def scan_dataset():
    # 1. 找到所有的 JSON 文件
    json_files = glob.glob(os.path.join(DATA_DIR, "*.json"))

    if len(json_files) == 0:
        print(f"❌ 错误: 在 {DATA_DIR} 里没找到任何 .json 文件！")
        return

    print(f"🚀 开始扫描 {len(json_files)} 个文件...")

    class_counter = Counter()

    # 2. 逐个打开读取
    for jf in tqdm(json_files):
        try:
            with open(jf, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 兼容两种常见格式：
            # 格式 A: LabelMe/原始标注 (有 'shapes' 列表)
            if 'shapes' in data:
                for shape in data['shapes']:
                    label = shape.get('label', 'unknown')
                    class_counter[label] += 1

            # 格式 B: 某些 DeepLab 生成的格式 (可能有 'segments_info' 或直接是对象)
            elif 'segments_info' in data:
                # 这种情况比较少见于单图json，但为了保险
                pass

                # 格式 C: 你之前程序生成的自定义 JSON (假设它是简单的字典)
            # 如果你的 json 长得不一样，可能需要调整这里

        except Exception as e:
            print(f"⚠️ 读取 {os.path.basename(jf)} 失败: {e}")

    # 3. 汇报结果
    print("\n" + "=" * 30)
    print("📊 数据集类别统计报告")
    print("=" * 30)

    if len(class_counter) == 0:
        print("⚠️ 没在 JSON 里找到任何类别标签！可能 JSON 结构不同。")
        # 尝试打印一个 JSON 的内容给用户看
        with open(json_files[0], 'r', encoding='utf-8') as f:
            print(f"🔍 调试 - 第一个 JSON 的内容: {json.load(f)}")
    else:
        print(f"共发现 {len(class_counter)} 种不同的标签：\n")

        # 你的预期列表
        expected_stuff = ['vegetation', 'bare', 'impervious']
        expected_things = ['tree_a', 'tree_b', 'tree_c', 'tree_d']

        found_stuff = []
        found_things = []
        found_unknown = []

        for label, count in class_counter.most_common():
            print(f"  - {label:<15} : 出现了 {count:>6} 次")

            # 自动归类检查
            clean_label = label.strip().lower()
            if clean_label in expected_stuff:
                found_stuff.append(clean_label)
            elif clean_label in expected_things:
                found_things.append(clean_label)
            else:
                found_unknown.append(clean_label)

        print("\n" + "-" * 30)
        print("✅ 验证结论：")

        # 验证 Stuff
        if len(found_stuff) == 3:
            print("🟢 背景类 (Stuff)   : 3/3 齐了！ (vegetation, bare, impervious)")
        else:
            print(f"🔴 背景类 (Stuff)   : 缺！只找到了 {found_stuff}")

        # 验证 Things
        if len(found_things) == 4:
            print("🟢 实例类 (Things)  : 4/4 齐了！ (tree_a, tree_b, tree_c, tree_d)")
        else:
            print(f"🔴 实例类 (Things)  : 缺！只找到了 {found_things}")

        if found_unknown:
            print(f"⚠️ 警告: 发现了预期之外的类别: {found_unknown}")


if __name__ == "__main__":
    scan_dataset()