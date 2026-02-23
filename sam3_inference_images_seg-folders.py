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

BOX_THR = 0.53
COLOR = (255, 0, 255)

def draw_box_on_image(image, box, confidence, color=(0, 255, 0), font_size=40):
    """
    Draws a rectangle on a given PIL image using the provided box coordinates in xywh format.
    :param image: PIL.Image - The image on which to draw the rectangle.
    :param box: tuple - A tuple (x, y, w, h) representing the top-left corner, width, and height of the rectangle.
    :param color: tuple - A tuple (R, G, B) representing the color of the rectangle. Default is red.
    :return: PIL.Image - The image with the rectangle drawn on it.
    """
    # Ensure the image is in RGB mode
    image = image.convert("RGB")
    # Unpack the box coordinates
    x, y, w, h = box
    x, y, w, h = int(x), int(y), int(w), int(h)
    # Get the pixel data
    pixels = image.load()
    # Draw the top and bottom edges
    for i in range(x, x + w):
        pixels[i, y] = color
        pixels[i, y + h - 1] = color
        pixels[i, y + 1] = color
        pixels[i, y + h] = color
        pixels[i, y - 1] = color
        pixels[i, y + h - 2] = color
    # Draw the left and right edges
    for j in range(y, y + h):
        pixels[x, j] = color
        pixels[x + 1, j] = color
        pixels[x - 1, j] = color
        pixels[x + w - 1, j] = color
        pixels[x + w, j] = color
        pixels[x + w - 2, j] = color

    # Draw the confidence text on the top-left corner of the box
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/home/fhy/.local/share/fonts/Arial.TTF", font_size)
    text = f"{confidence:.2f}"  # Format confidence to 2 decimal places
    text_bbox = draw.textbbox((x, y), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    # Draw a background for the text to make it readable
    draw.rectangle([x, y - text_height, x + text_width, y], fill=color)
    draw.text((x, y - text_height), text, fill=(255, 255, 255), font=font)

    return image

def convert2labelme_dict(bbox, polys, group_id):
    shapes_list = []
    x0, y0, x1, y1 = bbox
    bbox_ann = dict(
        label="fish",
        points=[[x0, y0], [x1, y1]],
        group_id=group_id,
        description="",
        shape_type="rectangle",
        flags={},
        mask=None,
    )
    shapes_list.append(bbox_ann)

    for _poly in polys:
        seg_poly_points = []
        for i in range(0, len(_poly), 2):
            _x = _poly[i]
            _y = _poly[i+1]
            seg_poly_points.append([_x, _y])
        seg_ann = dict(
            label="fish",
            points=seg_poly_points,
            group_id=group_id,
            description="",
            shape_type="polygon",
            flags={},
            mask=None,
        )

        shapes_list.append(seg_ann)

    return shapes_list
            

    

def mask2polygons(
    mask,
    min_area=10.0,
    approx_epsilon=1.0,
    external_only=True,
):
    """
    Convert a binary instance mask (H,W) to COCO polygon segmentation.

    Returns:
        polygons: List of polygons, each polygon is a flat list [x1,y1,x2,y2,...].
                  For disconnected components, returns multiple polygons.
                  If mask is empty, returns [].
    Notes:
        - COCO polygon cannot represent holes reliably. If your mask may contain holes,
          prefer exporting RLE instead.
        - approx_epsilon controls contour simplification (in pixels). Set to None or 0
          to keep more points.
    """

    mask = (mask > 0).astype(np.uint8)

    if mask.sum() == 0:
        return []

    mode = cv2.RETR_EXTERNAL if external_only else cv2.RETR_CCOMP
    contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)

    polygons=[]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        if approx_epsilon is not None and approx_epsilon > 0:
            cnt = cv2.approxPolyDP(cnt, approx_epsilon, True)

        cnt = cnt.reshape(-1, 2)  # (N,2)
        if cnt.shape[0] < 3:
            continue

        poly = cnt.flatten().astype(float).tolist()
        # COCO 要求至少 3 点 => 至少 6 个数
        if len(poly) >= 6:
            polygons.append(poly)

    return polygons

def inf_single_image_labelme(processor, img_path, save_path, text_prompt="fish"):
    img_name = os.path.split(img_path)[-1]

    image = Image.open(img_path)
    img_w, img_h = image.size

    inference_state = processor.set_image(image)
    outputs = processor.set_text_prompt(state=inference_state, prompt=text_prompt)

    labelme_dict = dict(
        version="5.6.1",
        flags={},
        shapes=[],
        imagePath=img_name,
        imageData=None,
        imageHeight=img_h,
        imageWidth=img_w
    )

    # ========== 关键鲁棒性处理：无检测结果直接跳过 ==========
    # outputs["scores"] 是 Tensor，可能 shape = [0]
    scores = outputs.get("scores", None)
    if scores is None or not torch.is_tensor(scores) or scores.numel() == 0:
        print(f"[Skip] No detections: {img_path}")
        return labelme_dict

    # 判断 img_path 是否包含 'single'
    if "single" in img_path:
        # 取最大 score 的那个结果
        max_score_idx = int(torch.argmax(scores).item())
        score = float(scores[max_score_idx].item())

        box = outputs["boxes"][max_score_idx]
        x0, y0, x1, y1 = (
            round(box[0].item()),
            round(box[1].item()),
            round(box[2].item()),
            round(box[3].item()),
        )

        mask = outputs["masks"][max_score_idx]
        mask = mask.squeeze(0).cpu().numpy()
        poly_seg = mask2polygons(mask)

        shapes_instance = convert2labelme_dict((x0, y0, x1, y1), poly_seg, group_id=0)
        labelme_dict["shapes"].extend(shapes_instance)

    else:
        # 原逻辑：遍历所有结果，过阈值则保存
        for i in range(scores.shape[0]):
            score = float(scores[i].item())
            if score >= BOX_THR:
                box = outputs["boxes"][i]
                x0, y0, x1, y1 = (
                    round(box[0].item()),
                    round(box[1].item()),
                    round(box[2].item()),
                    round(box[3].item()),
                )

                mask = outputs["masks"][i]
                mask = mask.squeeze(0).cpu().numpy()
                poly_seg = mask2polygons(mask)

                shapes_instance = convert2labelme_dict((x0, y0, x1, y1), poly_seg, group_id=i)
                labelme_dict["shapes"].extend(shapes_instance)

    ann_name = os.path.splitext(img_name)[0] + ".json"
    with open(os.path.join(save_path, ann_name), "w") as f:
        json.dump(labelme_dict, f)

    return labelme_dict


def main():
    # Load the model
    model = build_sam3_image_model()
    processor = Sam3Processor(model)

    root_path = '/media/fhy/Elements/fxc/jpg-json'

    all_imgs = []

    for _sub in os.listdir(root_path):
        # print(_sub)
        for _sub_sub in os.listdir(os.path.join(root_path, _sub)):
            # anns = glob(os.path.join(root_path, _sub, _sub_sub, 'left', '*.json'))
            # for ann in anns:
            #     os.remove(ann)
            all_imgs.extend(glob(os.path.join(root_path, _sub, _sub_sub, 'left', '*.jpg')))
    
    print(f"[Scan] Found {len(all_imgs)} images under: {root_path}")

    # tqdm：显示总进度、速度、ETA
    pbar = tqdm(all_imgs, total=len(all_imgs), desc="Processing images", dynamic_ncols=True)

    for img_path in pbar:
        # print(img_path)
        save_path = os.path.split(img_path)[0]
        # print(save_path)
        inf_single_image_labelme(processor=processor, img_path=img_path, save_path=save_path, text_prompt='fish')




if __name__ == '__main__':
    main()

