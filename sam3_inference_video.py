import torch
#################################### For Image ####################################
from PIL import Image, ImageDraw, ImageFont
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_video_predictor
from sam3 import build_sam3_image_model
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import generate_colors
import numpy as np
from torchvision.ops import masks_to_boxes

import os

BOX_THR = 0.7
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

def prepare_masks_for_visualization(frame_to_output):
    # frame_to_obj_masks --> {frame_idx: {'output_probs': np.array, `out_obj_ids`: np.array, `out_binary_masks`: np.array}}
    for frame_idx, out in frame_to_output.items():
        _processed_out = {}
        for idx, obj_id in enumerate(out["out_obj_ids"].tolist()):
            if out["out_binary_masks"][idx].any():
                _processed_out[obj_id] = out["out_binary_masks"][idx]
        frame_to_output[frame_idx] = _processed_out
    return frame_to_output

def draw_box_on_image(image, box, confidence, id, color=(0, 255, 0), font_size=40):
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

# Load the model
video_predictor = build_sam3_video_predictor()
video_path = "/home/fhy/codefield/SAM/sam3/sam3_test_imgs/video_tem_path" # a JPEG folder or an MP4 video file

image = Image.open("sam3_test_imgs/000300.jpg")
np_img = np.array(image)

np_img_left = np_img[:,:1520,:]
np_img_right = np_img[:,1520:,:]

img_left = Image.fromarray(np_img_left)
img_right = Image.fromarray(np_img_right)

img_left.save(os.path.join(video_path, '0.jpg'))
img_right.save(os.path.join(video_path, '1.jpg'))

response = video_predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path=video_path,
    )
)

session_id = response["session_id"]

response = video_predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=response["session_id"],
        frame_index=0, # Arbitrary frame index
        text="goldfish",
    )
)

outputs_per_frame = propagate_in_video(video_predictor, session_id=session_id)
# outputs_per_frame = prepare_masks_for_visualization(outputs_per_frame)

left_out = outputs_per_frame[0]
right_out = outputs_per_frame[1]

common_ids, position_left, position_right = \
    np.intersect1d(left_out['out_obj_ids'], right_out['out_obj_ids'], return_indices=True)


# output = response["outputs"]

scale_img = 1520 # 这里我们分别处理的左右目图像，左右目图像均为 1520*1520 尺寸

for _i, (_left_id, _right_id) in enumerate(zip(position_left, position_right)):
    id = common_ids[_i]

    left_prob = left_out['out_probs'][_left_id]
    right_prob = right_out['out_probs'][_right_id]

    assert left_prob == right_prob

    prob = left_prob

    if prob > BOX_THR:
        left_bbox_xyxy = masks_to_boxes(torch.tensor(left_out['out_binary_masks'][_left_id]).unsqueeze(0)).squeeze()
        right_bbox_xyxy = masks_to_boxes(torch.tensor(right_out['out_binary_masks'][_right_id]).unsqueeze(0)).squeeze()

        left_x0, left_y0, left_x1, left_y1 = left_bbox_xyxy.tolist()
        right_x0, right_y0, right_x1, right_y1 = right_bbox_xyxy.tolist()

        image = draw_box_on_image(image, 
                                  (left_x0, left_y0, (left_x1-left_x0), (left_y1-left_y0)), 
                                  confidence=prob, 
                                  id=id, 
                                  color=COLORS[id], 
                                  font_size=40)
        
        image = draw_box_on_image(image, 
                                  (right_x0+1520, right_y0, (right_x1-right_x0), (right_y1-right_y0)), 
                                  confidence=prob, 
                                  id=id, 
                                  color=COLORS[id], 
                                  font_size=40)


image.save("006562_sam3_ids.jpg")







