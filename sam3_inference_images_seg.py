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

BOX_THR = 0.2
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

# Load the model
model = build_sam3_image_model()
processor = Sam3Processor(model)

img_name = "003440.jpg"
image = Image.open(img_name)
img_w, img_h = image.size

inference_state = processor.set_image(image)
# Prompt the model with text
outputs = processor.set_text_prompt(state=inference_state, prompt="fish")

labelme_dict = dict(
    version="5.6.1",
    flags={},
    shapes=[],
    imagePath=img_name,
    imageData=None,
    imageHeight=img_h,
    imageWidth=img_w
)

for i in range(len(outputs["scores"])):
    score = outputs["scores"][i].item()
    if score >= BOX_THR:
        box = outputs["boxes"][i]
        
        x0, y0, x1, y1 = round(box[0].item()), round(box[1].item()), round(box[2].item()), round(box[3].item())
        # assert x0 < 1520 and x1 < 1520 and y0 < 1520 and y1 < 1520
        xmin, xmax = min(x0, x1), max(x0, x1)
        ymin, ymax = min(y0, y1), max(y0, y1)
        xywh_tuple = (xmin, ymin, xmax-xmin, ymax-ymin)

        # mask = outputs["masks"][i]
        # mask = mask.squeeze(0).cpu().numpy()
        # poly_seg = mask2polygons(mask)

        # shapes_instance = convert2labelme_dict((x0, y0, x1, y1), poly_seg, group_id=i)

        # labelme_dict["shapes"].extend(shapes_instance)

        image = draw_box_on_image(image, xywh_tuple, score, color=COLOR)


image.save("sam3-test-fxc-res/6.jpg")
# with open("frame_0090.json", "w") as f:
#     json.dump(labelme_dict, f)







