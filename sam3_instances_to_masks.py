import torch
#################################### For Image ####################################
from PIL import Image, ImageDraw, ImageFont
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3 import build_sam3_image_model
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import generate_colors
import numpy as np
import cv2
import json
import os
from glob import glob
from tqdm import tqdm
import math
from pycocotools.coco import COCO
import pickle

def bbox_xywh2xyxy(bbox_xywh: np.ndarray) -> np.ndarray:
    """Transform the bbox format from xywh to x1y1x2y2.

    Args:
        bbox_xywh (ndarray): Bounding boxes (with scores),
            shaped (n, 4) or (n, 5). (left, top, width, height, [score])
    Returns:
        np.ndarray: Bounding boxes (with scores), shaped (n, 4) or
          (n, 5). (left, top, right, bottom, [score])
    """
    bbox_xyxy = bbox_xywh.copy()
    bbox_xyxy[:, 2] = bbox_xyxy[:, 2] + bbox_xyxy[:, 0]
    bbox_xyxy[:, 3] = bbox_xyxy[:, 3] + bbox_xyxy[:, 1]

    return bbox_xyxy

def inf_instances_per_image(processor, img_path, anns, save_path, text_prompt="goldfish"):
    image = Image.open(img_path)
    img_w, img_h = image.size

    for ann in anns:
        ann_id = ann['id']

        x, y, w, h = ann['bbox']
        xmin = float(x)
        ymin = float(y)
        xmax = float(x + w)
        ymax = float(y + h)
        # clamp 到图像范围
        xmin_i = max(0, min(img_w - 1, int(math.floor(xmin))))
        ymin_i = max(0, min(img_h - 1, int(math.floor(ymin))))
        xmax_i = max(0, min(img_w, int(math.ceil(xmax))))
        ymax_i = max(0, min(img_h, int(math.ceil(ymax))))

        instance_img = image.crop((xmin_i, ymin_i, xmax_i, ymax_i))
        inference_state = processor.set_image(instance_img)
        outputs = processor.set_text_prompt(state=inference_state, prompt=text_prompt)
        # ========== 关键鲁棒性处理：无检测结果直接跳过 ==========
        # outputs["scores"] 是 Tensor，可能 shape = [0]
        scores = outputs.get("scores", None)
        if scores is None or not torch.is_tensor(scores) or scores.numel() == 0:
            continue

        max_score_idx = int(torch.argmax(scores).item())
        score = float(scores[max_score_idx].item())

        mask = outputs["masks"][max_score_idx]
        mask = mask.squeeze(0).cpu().numpy()
        
        bin_img = (mask.astype(np.uint8) * 255)  # (H, W) uint8
        mask_img = os.path.join(save_path, f'{str(ann_id)}.png')
        Image.fromarray(bin_img, mode="L").save(mask_img)

        data = {
            "mask": mask.astype(np.bool_),  # (H, W) bool
            "shape": tuple(mask.shape),
            "src_image": str(img_path),
            "bbox_xywh": [x, y, w, h],
            "crop_xyxy_int": [xmin_i, ymin_i, xmax_i, ymax_i],
        }

        # 读取用 'rb'
        with open(os.path.join(save_path, f'{str(ann_id)}.pkl'), "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    # Load the model
    model = build_sam3_image_model()
    processor = Sam3Processor(model)

    imgs_root_path = '/home/fhy/datasets/rectified_images'
    save_root_path = '/mnt/d/datasets/instances_masks'
    ann_path = '/home/fhy/datasets/FishPose3dAnns.json'

    c = COCO(ann_path)

    for img_id in tqdm(c.getImgIds(), desc="Processing images", unit="img"):
        img_info = c.loadImgs(img_id)[0]
        img_name = img_info['file_name']

        ann_list = c.loadAnns(c.getAnnIds(imgIds=img_id))
        save_path = os.path.join(save_root_path, os.path.splitext(img_name)[0])
        os.makedirs(save_path, exist_ok=True)
        # {'category_id': 0, 'id': 0, 'image_id': 7093, 'iscrowd': 0, 'keypoints_visible': [1.0, 1.0, ..., 1.0], 'keypoints': [[...], [...], ...,[...]], 'num_keypoints': 15, 'bbox': [299.13708333232614, 235.20923858435287, 383.6796591332384, 374.48734316706566]}
        inf_instances_per_image(processor, os.path.join(imgs_root_path, img_name), ann_list, save_path)


if __name__ == '__main__':
    main()

