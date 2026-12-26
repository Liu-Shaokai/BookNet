
import os
import glob
import time
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from BookNet import BookNet


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, 'BookNet.pth')
DEFAULT_INPUT = os.path.join(SCRIPT_DIR, '..', 'Book100', 'distorted')
DEFAULT_OUTPUT = os.path.join(SCRIPT_DIR, 'results')


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.booknet = BookNet(num_attn_layers=4)

    def forward(self, x):
        bm_left, bm_right, bm_full = self.booknet(x)
        bm_full = (2 * (bm_full / 286.8) - 1) * 0.99
        return bm_full


def load_model(model, pth_path):
    pretrained = torch.load(pth_path, map_location='cpu')

    first_key = list(pretrained.keys())[0]
    if first_key.startswith('module.'):
        pretrained = {k[7:]: v for k, v in pretrained.items()}

    model.load_state_dict(pretrained, strict=True)
    print(f"[权重] 严格加载成功，共 {len(pretrained)} 个 key")
    return model


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def rectify(img_path, model, device):
    model.eval()
    im_ori = np.array(Image.open(img_path).convert('RGB')) / 255.0
    h, w, _ = im_ori.shape

    im = cv2.resize(im_ori, (288, 288)).transpose(2, 0, 1)
    im_tensor = torch.from_numpy(im).float().unsqueeze(0).to(device)

    with torch.no_grad():
        bm_full = model(im_tensor).cpu()

    bm0 = cv2.blur(cv2.resize(bm_full[0, 0].numpy(), (w, h)), (3, 3))
    bm1 = cv2.blur(cv2.resize(bm_full[0, 1].numpy(), (w, h)), (3, 3))
    lbl = torch.from_numpy(np.stack([bm0, bm1], axis=2)).unsqueeze(0)

    out = F.grid_sample(
        torch.from_numpy(im_ori).permute(2, 0, 1).unsqueeze(0).float(),
        lbl, align_corners=True, padding_mode='border'
    )
    result = ((out[0] * 255).permute(1, 2, 0).numpy())[:, :, ::-1].astype(np.uint8)
    return result


def main():
    parser = argparse.ArgumentParser(description='BookNet 文档矫正推理')
    parser.add_argument('--model',  default=DEFAULT_MODEL, help='模型权重路径 (.pth)')
    parser.add_argument('--input',  default=DEFAULT_INPUT, help='输入图像目录')
    parser.add_argument('--output', default=DEFAULT_OUTPUT, help='输出结果目录')
    args = parser.parse_args()

    model_path = os.path.abspath(args.model)
    input_dir  = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    os.makedirs(output_dir, exist_ok=True)

    device = get_device()
    print(f"设备: {device}")

    print(f"加载模型: {model_path}")
    model = Net()
    load_model(model.booknet, model_path)
    model = model.to(device)
    model.eval()
    print("模型加载完成")

    exts = ('*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG')
    img_list = []
    for ext in exts:
        img_list.extend(glob.glob(os.path.join(input_dir, ext)))
    img_list = sorted(img_list)

    if not img_list:
        print(f"在 {input_dir} 中未找到图像文件")
        return

    print(f"共找到 {len(img_list)} 张图像，输出到: {output_dir}")
    print('-' * 50)

    t0 = time.time()
    for i, img_path in enumerate(img_list, 1):
        fname = os.path.basename(img_path)
        name, ext = os.path.splitext(fname)
        out_path = os.path.join(output_dir, fname)

        try:
            t_start = time.time()
            rectified = rectify(img_path, model, device)
            cv2.imwrite(out_path, rectified)
            elapsed = time.time() - t_start
            print(f"[{i:3d}/{len(img_list)}] {fname}  →  {elapsed:.2f}s")
        except Exception as e:
            print(f"[{i:3d}/{len(img_list)}] {fname}  ×  错误: {e}")

    total = time.time() - t0
    print('-' * 50)
    print(f"完成！{len(img_list)} 张，总耗时 {total:.1f}s，"
          f"平均 {total/len(img_list):.2f}s/张")
    print(f"结果保存在: {output_dir}")


if __name__ == '__main__':
    main()
