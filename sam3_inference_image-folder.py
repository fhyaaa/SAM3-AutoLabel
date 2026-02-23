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
import json
from glob import glob
import os
from tqdm import tqdm

BOX_THR = 0.55
AREA_THR = 10*10
FONT_SIZE=40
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

    # calculate the area of bounding boxes
    # area = w * h

    # Draw the confidence text on the top-left corner of the box
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/home/fhy/.local/share/fonts/Arial.TTF", font_size)
    # text = f"conf={confidence:.2f}_area={area}_{w}x{h}"  # Format confidence to 2 decimal places
    text = f"{confidence:.2f}"  # Format confidence to 2 decimal places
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

def inf_single_image_vis(processor, img_path, save_path, text_prompt="goldfish"):
    img_name = os.path.split(img_path)[-1]

    image = Image.open(img_path)
    np_img = np.array(image)

    np_img_left = np_img[:,:1520,:]
    np_img_right = np_img[:,1520:,:]

    img_left = Image.fromarray(np_img_left)
    img_right = Image.fromarray(np_img_right)

    inference_state_left = processor.set_image(img_left)
    inference_state_right = processor.set_image(img_right)
    # Prompt the model with text
    outputs_left = processor.set_text_prompt(state=inference_state_left, prompt=text_prompt)
    outputs_right = processor.set_text_prompt(state=inference_state_right, prompt=text_prompt)


    scale_img = 1520 # 这里我们分别处理的左右目图像，左右目图像均为 1520*1520 尺寸

    for i in range(len(outputs_left["scores"])):
        score = outputs_left["scores"][i].item()
        box = torch.clamp(outputs_left["boxes"][i], min=0, max=scale_img-1)
        x0, y0, x1, y1 = round(box[0].item()), round(box[1].item()), round(box[2].item()), round(box[3].item())
        w, h = x1-x0, y1-y0
        area = w * h
        if score >= BOX_THR and area >= AREA_THR:
            xywh_tuple = (x0, y0, w, h)
            image = draw_box_on_image(image, xywh_tuple, score, color=COLOR)

    for i in range(len(outputs_right["scores"])):
        score = outputs_right["scores"][i].item()
        box = torch.clamp(outputs_right["boxes"][i], min=0, max=scale_img-1)
        x0, y0, x1, y1 = round(box[0].item())+1520, round(box[1].item()), round(box[2].item())+1520, round(box[3].item())
        w, h = x1-x0, y1-y0
        area = w * h
        if score >= BOX_THR and area >= AREA_THR:
            xywh_tuple = (x0, y0, x1-x0, y1-y0)
            image = draw_box_on_image(image, xywh_tuple, score, color=COLOR, font_size=FONT_SIZE)

    image.save(os.path.join(save_path, img_name))

def inf_single_image_labelme(processor, img_path, save_path, text_prompt="goldfish"):

    img_name = os.path.split(img_path)[-1]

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

    np_img_left = np_img[:,:1520,:]
    np_img_right = np_img[:,1520:,:]

    img_left = Image.fromarray(np_img_left)
    img_right = Image.fromarray(np_img_right)

    inference_state_left = processor.set_image(img_left)
    inference_state_right = processor.set_image(img_right)
    # Prompt the model with text
    outputs_left = processor.set_text_prompt(state=inference_state_left, prompt=text_prompt)
    outputs_right = processor.set_text_prompt(state=inference_state_right, prompt=text_prompt)

    validate_instances_num = 0

    scale_img = 1520 # 这里我们分别处理的左右目图像，左右目图像均为 1520*1520 尺寸

    for i in range(len(outputs_left["scores"])):
        score = outputs_left["scores"][i].item()
        box = torch.clamp(outputs_left["boxes"][i], min=0, max=scale_img-1)
        x0, y0, x1, y1 = round(box[0].item()), round(box[1].item()), round(box[2].item()), round(box[3].item())
        w, h = x1-x0, y1-y0
        area = w * h
        if score >= BOX_THR and area >= AREA_THR:
            shapes_instance = convert2labelme_dict((x0, y0, x1, y1))
            labelme_dict["shapes"].extend(shapes_instance)
            validate_instances_num += 1


    for i in range(len(outputs_right["scores"])):
        score = outputs_right["scores"][i].item()
        box = torch.clamp(outputs_right["boxes"][i], min=0, max=scale_img-1)
        x0, y0, x1, y1 = round(box[0].item())+1520, round(box[1].item()), round(box[2].item())+1520, round(box[3].item())
        w, h = x1-x0, y1-y0
        area = w * h
        if score >= BOX_THR and area >= AREA_THR:
            shapes_instance = convert2labelme_dict((x0, y0, x1, y1))
            labelme_dict["shapes"].extend(shapes_instance)
            validate_instances_num += 1

    if validate_instances_num == 0:
        os.remove(img_path)
    else:
        ann_name = os.path.splitext(img_name)[0] + '.json'
        with open(os.path.join(save_path, ann_name), "w") as f:
            json.dump(labelme_dict, f)


def main():
    # Load the model
    model = build_sam3_image_model()
    processor = Sam3Processor(model)

    # img_path = glob(os.path.join('/mnt/d/datasets/FishPose/DetAnnSam3/images', '*.jpg'))
    img_path = glob(os.path.join('sam3-test-fxc', '*.png'))

    for img in tqdm(img_path, desc="Processing Images", unit="image"):
        # save_dir = f'sam3_test_imgs_inference_res_confidence-thr_{BOX_THR:.2f}_{AREA_THR}-test'
        save_dir = 'sam3-test-fxc-res'
        os.makedirs(save_dir, exist_ok=True)
        inf_single_image_vis(processor=processor, img_path=img, save_path=save_dir)
        # inf_single_image_labelme(processor=processor, img_path=img, save_path=save_dir)

if __name__ == '__main__':
    main()








