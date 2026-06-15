import torch
import numpy as np
import cv2
import os
from sam2.build_sam import build_sam2_video_predictor

# 1. 初始化模型
device = torch.device("cuda")

# 配置使用我们刚才下载的 tiny 权重
model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
sam2_checkpoint = "./checkpoints/sam2.1_hiera_tiny.pt"

predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

# 2. 加载视频帧路径
video_dir = r"D:\AI_projects\videos\images\object_76\sam_data"
inference_state = predictor.init_state(video_path=video_dir)

# 3. 在第一帧 (frame_idx=0) 给定提示点
# 假设你观察到画面中心 (x=500, y=400) 是滚刷洗过的区域 (正样本点, label=1)
# (x=100, y=100) 是没洗到的泥带或背景 (负样本点, label=0)
points = np.array([[500, 400], [100, 100]], dtype=np.float32)
labels = np.array([1, 0], dtype=np.int32)

ann_frame_idx = 0  # 标注第 0 帧
ann_obj_id = 1     # 追踪对象的 ID

_, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,
    obj_id=ann_obj_id,
    points=points,
    labels=labels,
)

# 4. 自动向后传播，追踪整段视频！
print("开始视频追踪...")
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
    # out_mask_logits 是预测的“清洁带” Mask (形状为 [1, 1, H, W])
    # 将其二值化 (大于 0.0 为目标区域)
    mask = (out_mask_logits[0, 0] > 0.0).cpu().numpy()
    
    # --- 这里就是你后续接入 IPM 逆透视变换和面积统计的接口 ---
    # bev_mask = cv2.warpPerspective(mask.astype(np.uint8), homography_matrix, (width, height))
    # clean_area = np.sum(bev_mask == 1)
    # print(f"Frame {out_frame_idx} clean area: {clean_area} pixels")

print("追踪完毕！")