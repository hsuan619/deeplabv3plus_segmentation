
import cv2
import torch
from pathlib import Path
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.cityscapes import load_cityscapes_semantic
import matplotlib.pyplot as plt
import os

# === 註冊 Cityscapes dataset ===
def register_cityscapes_dataset():
    root = Path("./cityscapesScripts")  # ← 改成你的 Cityscapes 資料集根目錄
    img_dir_val = root / "leftImg8bit" / "val"
    gt_dir_val = root / "gtFine" / "val"

    name = "cityscapes_fine_sem_seg_val"
    if name in DatasetCatalog.list():
        DatasetCatalog.remove(name)
    if name in MetadataCatalog.list():
        MetadataCatalog.remove(name)

    DatasetCatalog.register(
        name, lambda: load_cityscapes_semantic(str(img_dir_val), str(gt_dir_val))
    )
    MetadataCatalog.get(name).set(
        stuff_classes=[
            "road", "sidewalk", "building", "wall", "fence", "pole",
            "traffic light", "traffic sign", "vegetation", "terrain",
            "sky", "person", "rider", "car", "truck", "bus",
            "train", "motorcycle", "bicycle"
        ],
        evaluator_type="sem_seg"
    )

# === 呼叫註冊 ===
register_cityscapes_dataset()

# === 設定路徑 ===
config_file = "./deeplab_v3_plus_R_103_os16_mg124_poly_90k_bs16.yaml"
weight_file = "./output/01/model_final.pth"
input_folder = Path("./inf/inf_img")
output_folder = Path("./inference_output")
output_folder.mkdir(parents=True, exist_ok=True)

# === 建立 Config ===
cfg = get_cfg()
add_deeplab_config(cfg)
cfg.merge_from_file(config_file)
cfg.MODEL.WEIGHTS = weight_file
cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
cfg.freeze()

# === 建立預測器 ===
predictor = DefaultPredictor(cfg)
metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0])

# === 找出所有圖片 ===
image_paths = sorted(input_folder.rglob("*.png"))
print(f"🔍 找到 {len(image_paths)} 張圖片可供推理")

# === 逐張推理 ===
for img_path in image_paths:
    print(f"▶ 推理中: {img_path}")

    # 讀取圖片
    image = cv2.imread(str(img_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 模型推理
    outputs = predictor(image)
    pred_mask = outputs["sem_seg"].argmax(dim=0).to("cpu").numpy()

    # 視覺化
    v = Visualizer(image_rgb, metadata=metadata, scale=1.0, instance_mode=ColorMode.IMAGE)
    v = v.draw_sem_seg(pred_mask)
    result = v.get_image()

    # 輸出結果檔案（保持原子資料夾結構）
    relative_path = img_path.relative_to(input_folder)
    save_path = output_folder / relative_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    print(f"✅ 已輸出: {save_path}")

print("🎉 批次推理全部完成！")
