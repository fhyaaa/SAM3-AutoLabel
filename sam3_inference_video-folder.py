import torch
#################################### For Image ####################################
from PIL import Image, ImageDraw, ImageFont
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3 import build_sam3_image_model
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_video_predictor
from sam3.visualization_utils import generate_colors
import numpy as np
import json
from glob import glob
import os
from tqdm import tqdm
from torchvision.ops import masks_to_boxes
import tempfile

import logging

# ============ 日志: 如果删除图片则打印提示信息 ============
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

MAX_IDs = 50

def gen_colors(max_ids=MAX_IDs):
    colors = generate_colors(n_colors=max_ids, n_samples=5000)      
    colors_255 = (colors * 255).round().astype(np.uint8)          
    color_tuples_255 = [tuple(map(int, c)) for c in colors_255]    
    return color_tuples_255

COLORS = gen_colors()

def propagate_in_video(predictor, session_id):
    # we will just propagate from frame 0 to the end of the video
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]

    return outputs_per_frame


FONT_SIZE=60 

def scale_xyxy_back(x0, y0, x1, y1, orig_w, orig_h, infer_w, infer_h):
    sx = float(orig_w) / float(infer_w)
    sy = float(orig_h) / float(infer_h)
    x0b = x0 * sx
    x1b = x1 * sx
    y0b = y0 * sy
    y1b = y1 * sy

    # clamp 到图像范围内（避免越界）
    x0b = max(0.0, min(x0b, orig_w - 1.0))
    x1b = max(0.0, min(x1b, orig_w - 1.0))
    y0b = max(0.0, min(y0b, orig_h - 1.0))
    y1b = max(0.0, min(y1b, orig_h - 1.0))
    return x0b, y0b, x1b, y1b

def draw_box_on_image(image, box, id, color=(0, 255, 0), font_size=40):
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
    text = f"id={id}"  # Format confidence to 2 decimal places
    text_bbox = draw.textbbox((x, y), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    # Draw a background for the text to make it readable
    draw.rectangle([x, y - text_height, x + text_width, y], fill=color)
    draw.text((x, y - text_height), text, fill=(255, 255, 255), font=font)

    return image

def convert2labelme_dict(bbox, group_id=None):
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

    return shapes_list

def inf_single_image_vis(video_predictor, img_path, save_path, text_prompt="goldfish"):
    img_name = os.path.split(img_path)[-1]
    img_idx = int(os.path.splitext(img_name)[0])

    box_thr = 0.8 if img_idx >= 4738 else 0.7
    area_thr = 200*200 if img_idx >= 4738 else 150*150

    image = Image.open(img_path)
    np_img = np.array(image)
    H, W, _ = np_img.shape
    np_img_left = np_img[:,:W//2,:]
    np_img_right = np_img[:,W//2:,:]

    img_left = Image.fromarray(np_img_left)
    img_right = Image.fromarray(np_img_right)
    
    tmp_dir = tempfile.mkdtemp(prefix="sam3_tmp_video_")
    img_left.save(os.path.join(tmp_dir, '0.jpg'))
    img_right.save(os.path.join(tmp_dir, '1.jpg'))

    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=tmp_dir,
        )
    )

    session_id = response["session_id"]

    response = video_predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=response["session_id"],
            frame_index=0, # Arbitrary frame index
            text=text_prompt,
        )
    )
    outputs_per_frame = propagate_in_video(video_predictor, session_id=session_id)
    left_out = outputs_per_frame[0]
    right_out = outputs_per_frame[1]

    common_ids, position_left, position_right = \
        np.intersect1d(left_out['out_obj_ids'], right_out['out_obj_ids'], return_indices=True)

    for _i, (_left_id, _right_id) in enumerate(zip(position_left, position_right)):
        id = common_ids[_i]

        left_prob = left_out['out_probs'][_left_id]
        right_prob = right_out['out_probs'][_right_id]

        prob = min(left_prob, right_prob)

        left_mask = torch.tensor(left_out['out_binary_masks'][_left_id], device='cpu', dtype=bool)
        right_mask = torch.tensor(right_out['out_binary_masks'][_right_id], device='cpu', dtype=bool)

        left_area = int(left_mask.sum().item())
        right_area = int(right_mask.sum().item())

        if prob > box_thr and left_area > area_thr and right_area > area_thr:

            left_bbox_xyxy = masks_to_boxes(left_mask.unsqueeze(0)).squeeze()
            right_bbox_xyxy = masks_to_boxes(right_mask.unsqueeze(0)).squeeze()

            lx0, ly0, lx1, ly1 = left_bbox_xyxy.tolist()
            rx0, ry0, rx1, ry1 = right_bbox_xyxy.tolist()
            
            image = draw_box_on_image(image, 
                                      (lx0, ly0, lx1-lx0, ly1-ly0), 
                                      id=id, 
                                      color=COLORS[id], 
                                      font_size=40)
            
            image = draw_box_on_image(image, 
                                      (rx0+1520, ry0, rx1-rx0, ry1-ry0), 
                                      id=id, 
                                      color=COLORS[id], 
                                      font_size=40)


    image.save(os.path.join(save_path, img_name))


    video_predictor.handle_request(dict(type="close_session", session_id=session_id))


def inf_single_image_labelme(video_predictor, img_path, save_path, text_prompt="goldfish"):
    img_name = os.path.split(img_path)[-1]
    img_idx = int(os.path.splitext(img_name)[0])
    box_thr = 0.8 if img_idx >= 4738 else 0.7
    area_thr = 200*200 if img_idx >= 4738 else 150*150

    image = Image.open(img_path)

    img_w, img_h = image.size
    labelme_dict = dict(
        version="5.6.1",
        flags={},
        shapes=[],
        imagePath=img_name,
        imageData=None,
        imageHeight=img_h,
        imageWidth=img_w
    )

    np_img = np.array(image)
    H, W, _ = np_img.shape
    np_img_left = np_img[:,:W//2,:]
    np_img_right = np_img[:,W//2:,:]

    img_left = Image.fromarray(np_img_left)
    img_right = Image.fromarray(np_img_right)
    
    tmp_dir = tempfile.mkdtemp(prefix="sam3_tmp_video_")
    img_left.save(os.path.join(tmp_dir, '000000.jpg'))
    img_right.save(os.path.join(tmp_dir, '000001.jpg'))

    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=tmp_dir,
        )
    )

    session_id = response["session_id"]

    response = video_predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=response["session_id"],
            frame_index=0, # Arbitrary frame index
            text=text_prompt,
        )
    )
    outputs_per_frame = propagate_in_video(video_predictor, session_id=session_id)
    left_out = outputs_per_frame[0]
    right_out = outputs_per_frame[1]

    common_ids, position_left, position_right = \
        np.intersect1d(left_out['out_obj_ids'], right_out['out_obj_ids'], return_indices=True)

    validate_instances_num = 0

    for _i, (_left_id, _right_id) in enumerate(zip(position_left, position_right)):
        id = int(common_ids[_i])

        left_prob = left_out['out_probs'][_left_id]
        right_prob = right_out['out_probs'][_right_id]

        prob = min(left_prob, right_prob)

        left_mask = torch.tensor(left_out['out_binary_masks'][_left_id], device='cpu', dtype=bool)
        right_mask = torch.tensor(right_out['out_binary_masks'][_right_id], device='cpu', dtype=bool)

        left_area = int(left_mask.sum().item())
        right_area = int(right_mask.sum().item())

        if prob > box_thr and left_area > area_thr and right_area > area_thr:

            left_bbox_xyxy = masks_to_boxes(left_mask.unsqueeze(0)).squeeze()
            right_bbox_xyxy = masks_to_boxes(right_mask.unsqueeze(0)).squeeze()

            lx0, ly0, lx1, ly1 = left_bbox_xyxy.tolist()
            rx0, ry0, rx1, ry1 = right_bbox_xyxy.tolist()
                
            left_shapes_instance = convert2labelme_dict((lx0, ly0, lx1, ly1), group_id=id)
            right_shapes_instance = convert2labelme_dict((rx0+1520, ry0, rx1+1520, ry1), group_id=id)
            labelme_dict["shapes"].extend(left_shapes_instance)
            labelme_dict["shapes"].extend(right_shapes_instance)

            validate_instances_num += 1

    if validate_instances_num == 0:
        logging.info(f"Delete images with no valid instances: {img_name}")
        os.remove(img_path)        
    else:
        ann_name = os.path.splitext(img_name)[0] + '.json'
        with open(os.path.join(save_path, ann_name), "w") as f:
            json.dump(labelme_dict, f)

    _ = video_predictor.handle_request(
        request=dict(
            type="close_session",
            session_id=session_id,
        )
    )


def main():
    # Load the model
    video_predictor = build_sam3_video_predictor()

    # img_path = glob(os.path.join('/media/fhy/F662E15E62E123D9/FishPose_det/rectified_images', '*.jpg'))
    img_path = ['003440.jpg']
    # img_path = glob(os.path.join('sam3_test_imgs', '*.jpg'))

    # for img in tqdm(img_path, desc="Processing Images", unit="image"):
    for img in img_path:
        # img_idx = os.path.splitext(os.path.split(img)[-1])[0]
        # print(int(img_idx))
        save_dir = '.'
        # save_dir = 'sam3_test_imgs_with_anns-4'
        # os.makedirs(save_dir, exist_ok=True)
        # inf_single_image_vis(
        #     video_predictor=video_predictor,
        #     img_path=img,
        #     save_path=save_dir,
        #     text_prompt="goldfish"
        # )
        inf_single_image_labelme(
            video_predictor=video_predictor,
            img_path=img,
            save_path=save_dir,
            text_prompt="goldfish"
        )

if __name__ == '__main__':
    main()








