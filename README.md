# <div align="center">BookNet: Dual-Page Book Image Rectification <br/>via Cross-Page Attention</div>



<div align="center">
  <a href="https://arxiv.org/abs/2601.21938"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2601.21938-CE0000?logo=arXiv&logoColor=white&labelColor=gray"></a>
  <a href="https://huggingface.co/datasets/skliu520/Book3D"><img alt="HuggingFace Dataset" src="https://img.shields.io/badge/🤗_HuggingFace-Book3D-FFBF00?labelColor=gray"></a>
  <a href="https://huggingface.co/datasets/skliu520/Book100"><img alt="HuggingFace Dataset" src="https://img.shields.io/badge/🤗_HuggingFace-Book100-FFBF00?labelColor=gray"></a>
  <a href="https://huggingface.co/skliu520/BookNet"><img alt="HuggingFace Model" src="https://img.shields.io/badge/🤗_HuggingFace-BookNet-FFBF00?labelColor=gray"></a>
  <a href="https://booknet.doctrp.top/"><img alt="Demo" src="https://img.shields.io/badge/🚀-Online_Demo-7B61FF?labelColor=gray"></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-008844?logo=opensourceinitiative&logoColor=white&labelColor=gray"></a>
</div>

Official implementation of [**Dual-Page Book Image Rectification via Cross-Page Attention**](https://ieeexplore.ieee.org/document/11749602) ([arXiv](https://arxiv.org/abs/2601.21938)).

BookNet rectifies photographed dual-page book images by explicitly modeling the geometric correlation between the two facing pages with a cross-page attention mechanism. We also release **Book3D**, a large-scale synthetic training set of dual-page book distortions, and **Book100**, a real-world benchmark for evaluation.


🔥 **Good news! Our work has been accepted by [IEEE Transactions on Multimedia](https://ieeexplore.ieee.org/document/11749602).**

✨ **Try it online:** we have released the pre-trained weights at 🤗 [skliu520/BookNet](https://huggingface.co/skliu520/BookNet) and deployed an online demo — visit [**booknet.doctrp.top**](https://booknet.doctrp.top/) or our 🤗 [Hugging Face Space](https://huggingface.co/spaces/skliu520/BookNet) to experience BookNet rectification in your browser.


## Model

The model is defined in [`BookNet.py`](./BookNet.py) in the root directory.

Pre-trained weights (`BookNet.pth`, MD5: `2fa1d8483a151de7c245f712329db2a8`) are available at the links below. Download `BookNet.pth` to the repository root.

| Model | Hugging Face | Baidu Netdisk | Online Demo |
| --- | --- | --- | --- |
| BookNet (`BookNet.pth`) | [skliu520/BookNet](https://huggingface.co/skliu520/BookNet) | [Link](https://pan.baidu.com/s/17wE7_cE7QKZZwMuAnEimig?pwd=j5jm) (code: `j5jm`) | [Self-hosted](https://booknet.doctrp.top/) · [Hugging Face Space](https://huggingface.co/spaces/skliu520/BookNet) |

## Inference

Install the dependencies:

```bash
pip install torch torchvision opencv-python pillow numpy
```

Run batch rectification with [`infer.py`](./infer.py):

```bash
# default: model=./BookNet.pth, input=../Book100/distorted, output=./results
python infer.py

# custom paths
python infer.py \
  --model /path/to/BookNet.pth \
  --input /path/to/input_images \
  --output /path/to/output
```

Input images are resized to 288×288 for the network; the rectified output keeps the original resolution. CPU is supported, and a CUDA device is used automatically when available.

## Datasets

| Dataset | Type | Hugging Face | Baidu Netdisk |
| --- | --- | --- | --- |
| Book3D | Synthetic training set | [skliu520/Book3D](https://huggingface.co/datasets/skliu520/Book3D) | [Link](https://pan.baidu.com/s/1aBL9MYqcRviWMeErxEYMBA?pwd=5hcf) (code: `5hcf`) |
| Book100 | Real-world benchmark | [skliu520/Book100](https://huggingface.co/datasets/skliu520/Book100) | [Link](https://pan.baidu.com/s/1dVh4reB4p3XWy7UBa6nxww?pwd=jynf) (code: `jynf`) |

> ⚠️ **Note.** Book3D and Book100 are released **for non-commercial scientific research purposes only**. The book pages contained in these datasets may be subject to third-party copyright, and the datasets must not be used for any commercial purpose or redistributed for commercial use. By downloading them you agree to these terms.

## Eval

Please refer to the evaluation code in the [`eval`](./eval) folder.

## Citation

```bibtex
@article{liu2026booknet,
  title={BookNet: Book Image Rectification via Cross-Page Attention Network},
  author={Liu, Shaokai and Feng, Hao and Luan, Bozhi and Hou, Min and Deng, Jiajun and Zhou, Wengang},
  journal={arXiv preprint arXiv:2601.21938},
  year={2026}
}
```

## License

The code in this repository is released under the [MIT License](./LICENSE). Note that the license covers the code only; the accompanying datasets (Book3D and Book100) are provided for non-commercial academic research use, as stated above.

## Acknowledgement

The codes are largely based on [DocUNet](https://www3.cs.stonybrook.edu/~cvl/docunet.html), [DewarpNet](https://github.com/cvlab-stonybrook/DewarpNet), [UVDoc](https://github.com/tanguymagne/UVDoc) and [PaddleOCR-VL](https://github.com/PaddlePaddle/PaddleOCR/). Thanks for their wonderful works.

## Contact

For commercial usage, please contact Shaokai Liu ([liushoakai@hfut.edu.cn](liushoakai@hfut.edu.cn)).
