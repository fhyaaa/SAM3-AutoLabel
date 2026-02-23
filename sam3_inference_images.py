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

BOX_THR = 0.8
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

# Load the model
model = build_sam3_image_model()
processor = Sam3Processor(model)

image = Image.open("006562.jpg")
np_img = np.array(image)

np_img_left = np_img[:,:1520,:]
np_img_right = np_img[:,1520:,:]

img_left = Image.fromarray(np_img_left)
img_right = Image.fromarray(np_img_right)

# img_left.save("006562_left.jpg")
# img_right.save("006562_right.jpg")

inference_state_left = processor.set_image(img_left)
inference_state_right = processor.set_image(img_right)
# Prompt the model with text
outputs_left = processor.set_text_prompt(state=inference_state_left, prompt="goldfish")
outputs_right = processor.set_text_prompt(state=inference_state_right, prompt="goldfish")
# Get the masks, bounding boxes, and scores
# boxes_left, scores_left = output_left["boxes"], output_left["scores"]
# boxes_right, scores_right = output_right["boxes"], output_right["scores"]
# plot_results(image, output)

scale_img = 1520 # 这里我们分别处理的左右目图像，左右目图像均为 1520*1520 尺寸

for i in range(len(outputs_left["scores"])):
    score = outputs_left["scores"][i].item()
    if score >= BOX_THR:
        box = torch.clamp(outputs_left["boxes"][i], min=0, max=scale_img-1)
        x0, y0, x1, y1 = round(box[0].item()), round(box[1].item()), round(box[2].item()), round(box[3].item())
        # assert x0 < 1520 and x1 < 1520 and y0 < 1520 and y1 < 1520
        xmin, xmax = min(x0, x1), max(x0, x1)
        ymin, ymax = min(y0, y1), max(y0, y1)
        xywh_tuple = (xmin, ymin, xmax-xmin, ymax-ymin)
        image = draw_box_on_image(image, xywh_tuple, score, color=COLOR)

for i in range(len(outputs_right["scores"])):
    score = outputs_right["scores"][i].item()
    if score >= BOX_THR:
        box = torch.clamp(outputs_right["boxes"][i], min=0, max=scale_img-1)
        x0, y0, x1, y1 = round(box[0].item())+1520, round(box[1].item()), round(box[2].item())+1520, round(box[3].item())
        # assert x0 < 1520 and x1 < 1520 and y0 < 1520 and y1 < 1520
        xywh_tuple = (x0, y0, x1-x0, y1-y0)
        
        image = draw_box_on_image(image, xywh_tuple, score, color=COLOR, font_size=50)

image.save("006562_sam3res.jpg")







