# 这是一个使用 sam3 进行自动标注的仓库
# This project is based on the official SAM3 implementation from facebookresearch/sam3, with additional utilities for auto-labeling workflows.

## 0. 环境配置

1. python版本，cuda版本基础环境配置。注意，官方仓库建议 `Python 3.12 or higher`, `PyTorch 2.7 or higher`, `CUDA-compatible GPU with CUDA 12.6 or higher`。我的基础环境配置为：

2. ```
   (sam3) fhy@fhy-PC:~/codefield/SAM/sam3$ nvcc -V
   nvcc: NVIDIA (R) Cuda compiler driver
   Copyright (c) 2005-2024 NVIDIA Corporation
   Built on Tue_Oct_29_23:50:19_PDT_2024
   Cuda compilation tools, release 12.6, V12.6.85
   Build cuda_12.6.r12.6/compiler.35059454_0
   (sam3) fhy@fhy-PC:~/codefield/SAM/sam3$ python --version
   Python 3.12.12
   (sam3) fhy@fhy-PC:~/codefield/SAM/sam3$ python ~/codefield/test/test_env.py 
   CUDA版本: 12.6
   Pytorch版本: 2.7.0+cu126
   cudnn版本: 90501
   显卡是否可用: 可用
   显卡数量: 1
   是否支持BF16数字格式: 支持
   当前显卡型号: NVIDIA GeForce RTX 3060
   当前显卡的CUDA算力: (8, 6)
   当前显卡的总显存: 11.6572265625 GB
   是否支持TensorCore: 支持
   当前显卡的显存使用率: 0.0 %
   ```

3. pip 安装的库

   ```
   (sam3) fhy@fhy-PC:~/codefield/SAM/sam3$ pip list
   Package                   Version            Editable project location
   ------------------------- ------------------ ----------------------------
   absl-py                   2.3.1
   antlr4-python3-runtime    4.9.3
   anyio                     4.12.0
   argon2-cffi               25.1.0
   argon2-cffi-bindings      25.1.0
   arrow                     1.4.0
   asttokens                 3.0.1
   async-lru                 2.0.5
   attrs                     25.4.0
   babel                     2.17.0
   beautifulsoup4            4.14.3
   black                     24.2.0
   bleach                    6.3.0
   certifi                   2025.11.12
   cffi                      2.0.0
   charset-normalizer        3.4.4
   click                     8.3.1
   cloudpickle               3.1.2
   comm                      0.2.3
   contourpy                 1.3.3
   coverage                  7.13.1
   cycler                    0.12.1
   debugpy                   1.8.19
   decorator                 5.2.1
   decord                    0.6.0
   defusedxml                0.7.1
   einops                    0.8.1
   executing                 2.2.1
   fairscale                 0.4.13
   fastjsonschema            2.21.2
   filelock                  3.20.0
   fonttools                 4.61.1
   fqdn                      1.5.1
   fsspec                    2025.12.0
   ftfy                      6.1.1
   fvcore                    0.1.5.post20221221
   gitdb                     4.0.12
   GitPython                 3.1.31
   grpcio                    1.76.0
   h11                       0.16.0
   hf-xet                    1.2.0
   httpcore                  1.0.9
   httpx                     0.28.1
   huggingface_hub           1.2.3
   hydra-core                1.3.2
   idna                      3.11
   ImageIO                   2.37.2
   iniconfig                 2.3.0
   iopath                    0.1.10
   ipycanvas                 0.14.3
   ipykernel                 7.1.0
   ipympl                    0.9.8
   ipython                   9.8.0
   ipython_pygments_lexers   1.1.1
   ipywidgets                8.1.8
   isoduration               20.11.0
   jedi                      0.19.2
   Jinja2                    3.1.6
   joblib                    1.5.3
   json5                     0.12.1
   jsonpointer               3.0.0
   jsonschema                4.25.1
   jsonschema-specifications 2025.9.1
   jupyter                   1.1.1
   jupyter_client            8.7.0
   jupyter-console           6.6.3
   jupyter_core              5.9.1
   jupyter-events            0.12.0
   jupyter-lsp               2.3.0
   jupyter_server            2.17.0
   jupyter_server_terminals  0.5.3
   jupyterlab                4.5.1
   jupyterlab_pygments       0.3.0
   jupyterlab_server         2.28.0
   jupyterlab_widgets        3.0.16
   kiwisolver                1.4.9
   lark                      1.3.1
   lazy_loader               0.4
   libcst                    1.8.6
   lightning-utilities       0.15.2
   llvmlite                  0.46.0
   Markdown                  3.10
   MarkupSafe                2.1.5
   matplotlib                3.10.8
   matplotlib-inline         0.2.1
   mistune                   3.2.0
   moreorless                0.5.0
   mpmath                    1.3.0
   mypy_extensions           1.1.0
   nbclient                  0.10.4
   nbconvert                 7.16.6
   nbformat                  5.10.4
   nest-asyncio              1.6.0
   networkx                  3.6.1
   notebook                  7.5.1
   notebook_shim             0.2.4
   numba                     0.63.1
   numpy                     1.26.4
   nvidia-cublas-cu12        12.6.4.1
   nvidia-cuda-cupti-cu12    12.6.80
   nvidia-cuda-nvrtc-cu12    12.6.77
   nvidia-cuda-runtime-cu12  12.6.77
   nvidia-cudnn-cu12         9.5.1.17
   nvidia-cufft-cu12         11.3.0.4
   nvidia-cufile-cu12        1.11.1.6
   nvidia-curand-cu12        10.3.7.77
   nvidia-cusolver-cu12      11.7.1.2
   nvidia-cusparse-cu12      12.5.4.2
   nvidia-cusparselt-cu12    0.6.3
   nvidia-nccl-cu12          2.26.2
   nvidia-nvjitlink-cu12     12.6.85
   nvidia-nvtx-cu12          12.6.77
   omegaconf                 2.3.0
   opencv-python             4.11.0.86
   packaging                 25.0
   pandas                    2.3.3
   pandocfilters             1.5.1
   parso                     0.8.5
   pathspec                  1.0.2
   pexpect                   4.9.0
   pillow                    12.0.0
   pip                       25.3
   platformdirs              4.5.1
   pluggy                    1.6.0
   portalocker               3.2.0
   prometheus_client         0.23.1
   prompt_toolkit            3.0.52
   protobuf                  6.33.2
   psutil                    7.2.0
   ptyprocess                0.7.0
   pure_eval                 0.2.3
   pycocotools               2.0.11
   pycparser                 2.23
   Pygments                  2.19.2
   pyparsing                 3.3.1
   PyQt5                     5.15.11
   PyQt5-Qt5                 5.15.18
   PyQt5_sip                 12.17.2
   pytest                    9.0.2
   pytest-cov                7.0.0
   python-dateutil           2.9.0.post0
   python-json-logger        4.0.0
   python-rapidjson          1.23
   pytz                      2025.2
   PyYAML                    6.0.3
   pyzmq                     27.1.0
   referencing               0.37.0
   regex                     2025.11.3
   requests                  2.32.5
   rfc3339-validator         0.1.4
   rfc3986-validator         0.1.1
   rfc3987-syntax            1.1.0
   rpds-py                   0.30.0
   ruff-api                  0.1.0
   safetensors               0.7.0
   sam3                      0.1.0              /home/fhy/codefield/SAM/sam3
   scikit-image              0.26.0
   scikit-learn              1.8.0
   scipy                     1.16.3
   Send2Trash                1.8.3
   setuptools                80.9.0
   shellingham               1.5.4
   six                       1.17.0
   smmap                     5.0.2
   socksio                   1.0.0
   soupsieve                 2.8.1
   stack-data                0.6.3
   stdlibs                   2025.10.28
   submitit                  1.5.4
   sympy                     1.14.0
   tabulate                  0.9.0
   tensorboard               2.20.0
   tensorboard-data-server   0.7.2
   termcolor                 3.3.0
   terminado                 0.18.1
   threadpoolctl             3.6.0
   tifffile                  2025.12.20
   timm                      1.0.22
   tinycss2                  1.4.0
   toml                      0.10.2
   tomlkit                   0.13.3
   torch                     2.7.0+cu126
   torchaudio                2.7.0+cu126
   torchmetrics              1.8.2
   torchvision               0.22.0+cu126
   tornado                   6.5.4
   tqdm                      4.67.1
   trailrunner               1.4.0
   traitlets                 5.14.3
   triton                    3.3.0
   typer-slim                0.20.1
   typing_extensions         4.15.0
   tzdata                    2025.3
   ufmt                      2.8.0
   uri-template              1.3.0
   urllib3                   2.6.2
   usort                     1.0.2
   wcwidth                   0.2.14
   webcolors                 25.10.0
   webencodings              0.5.1
   websocket-client          1.9.0
   Werkzeug                  3.1.4
   wheel                     0.45.1
   widgetsnbextension        4.0.15
   yacs                      0.1.8
   yt-dlp                    2025.12.8
   zstandard                 0.25.0
   ```

## 1. 使用 sam3 推理，得到检测框标注和分割多边形标注

1. 加载 sam3 模型

   ```python
   from sam3.model_builder import build_sam3_image_model
   from sam3.model.sam3_image_processor import Sam3Processor
   # Load the model
   # 这里是从 hugging face 加载预训练权重，在大陆使用需要开启代理
   model = build_sam3_image_model()
   processor = Sam3Processor(model)
   ```

2. 加载图像

   ```python
   from PIL import Image
   image = Image.open(img_path)
   ```

3. 推理

   ```python
   inference_state = processor.set_image(image)
   outputs = processor.set_text_prompt(state=inference_state, prompt=text_prompt) # text_prompt 是提示词, 例如我要标注的对象是金鱼, text_prompt 设置为 'goldfish'
   ```

4. 得到推理结果

   ```python
   # 假设有 N 个检测结果
   scores = outputs.get("scores", None) # torch.Tensor shape: torch.Size([N])
   mask = outputs["masks"] # torch.Tensor shape: torch.Size([N, 1, img_w, img_h])
   box = outputs["boxes"] # torch.Tensor shape: torch.Size([N, 4])
   ```

5. 保存为 coco 格式标注

   1. 保存 bbox

      ```python
      # sam3 的推理结果是 x0, y0, x1, y1 格式，保存为 coco 格式标注需转换为 xywh 格式
      def bbox_xyxy2xywh(bbox_xyxy: np.ndarray) -> np.ndarray:
          """Transform the bbox format from x1y1x2y2 to xywh.
      
          Args:
              bbox_xyxy (np.ndarray): Bounding boxes (with scores), shaped (n, 4) or
                  (n, 5). (left, top, right, bottom, [score])
      
          Returns:
              np.ndarray: Bounding boxes (with scores),
                shaped (n, 4) or (n, 5). (left, top, width, height, [score])
          """
          bbox_xywh = bbox_xyxy.copy()
          bbox_xywh[:, 2] = bbox_xywh[:, 2] - bbox_xywh[:, 0]
          bbox_xywh[:, 3] = bbox_xywh[:, 3] - bbox_xywh[:, 1]
      
          return bbox_xywh
      ```

   2. 保存 segmentation

      ```python
      # 将二值图 mask 转换为 polygon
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
      ```

## 2. 多相机系统下，标注不同相机中对应实例

1. 在多相机同步采集场景下，同一时间戳下由不同相机拍摄的多帧图像，可以等价地视为：**物体处于静止状态，而相机沿多相机阵列的空间分布轨迹进行移动采样所获得的连续帧序列**。

   基于这一假设，本项目采用 **SAM3 的视频跟踪与分割功能** 进行推理处理。具体实现流程如下：

   1. 将多相机在同一时间点采集的多张图像按照预设顺序保存至一个临时文件夹；
   2. 将该文件夹作为 SAM3 视频模式的输入；
   3. 利用 SAM3 支持“连续帧文件夹输入”的特性，将其视作视频序列进行统一的跟踪与分割推理。

   该方法能够复用 sam3 的视频时序建模能力，实现跨视角的一致性分割与目标跟踪。本项目实验基于双目相机系统开展，因此后续代码实现均围绕双目相机采集的左右目图像对设计与处理。这些代码非常容易扩展到多相机系统采集的多目图像。

2. 处理输入

   ```python
   import tempfile
   image = Image.open("sam3_test_imgs/000300.jpg")
   np_img = np.array(image)
   np_img_left = np_img[:,:1520,:]
   np_img_right = np_img[:,1520:,:]
   # 得到不同视角图像
   img_left = Image.fromarray(np_img_left)
   img_right = Image.fromarray(np_img_right)
   # 保存为临时文件
   # 输入 sam3 连续帧文件夹时，文件夹中的图片必须保存为 '<frame_index>.jpg' 的格式
   img_left.save(os.path.join(video_path, '0.jpg'))
   img_right.save(os.path.join(video_path, '1.jpg'))
   ```

3. 推理

   ```python
   # Load the model
   video_predictor = build_sam3_video_predictor()
   response = video_predictor.handle_request(
       request=dict(
           type="start_session",
           resource_path=tmp_dir, # 临时文件夹
       )
   )
   session_id = response["session_id"]
   response = video_predictor.handle_request(
       request=dict(
           type="add_prompt",
           session_id=response["session_id"],
           frame_index=0, # Arbitrary frame index
           text=text_prompt, # 提示词，示例：'goldfish'
       )
   )    
   # 返回推理结果
   outputs_per_frame = propagate_in_video(video_predictor, session_id=session_id)
   # 推理结束后记得 close_session 否则会一直占用显存，推理下一组图片时容易 cuda out of memory
   _ = video_predictor.handle_request(
       request=dict(
           type="close_session",
           session_id=session_id,
       )
   )
   ```

4. 得到推理结果

   ```python
   from torchvision.ops import masks_to_boxes
   outputs_per_frame = propagate_in_video(video_predictor, session_id=session_id) # dict 其中 key 是 int，是每一帧的 frame_index
   left_out = outputs_per_frame[0]
   right_out = outputs_per_frame[1]
   left_obj_ids = left_out['out_obj_ids'] # np 数组，形状为 (N,) 
   left_probs = left_out['out_probs'] # np 数组，形状为 (N,) 
   left_masks = left_out['out_binary_masks'] # np 数组，形状为 (N, img_h, img_w) 
   left_bbox_xyxy = masks_to_boxes(left_mask.unsqueeze(0)).squeeze() # 使用 torchvision 提供的 masks_to_boxes 方法从 mask 生成检测框 bbox
   ```

5. 结果展示

![006562_sam3_ids](./006562_sam3_ids.jpg)