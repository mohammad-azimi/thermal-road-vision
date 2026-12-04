# Thermal Road Vision

Thermal road-scene perception for people, cars and bicycles. The project includes a YOLOv8n detector, a controlled evaluation of thermal crop classification with 1, 5 and 10 labeled examples per class, and a demo that classifies the detector's boxes.

## Results

### Combined YOLO and few-shot demo

This held-out FLIR-Aligned frame is shown as reference boxes, YOLOv8n detections, and 10-shot ResNet-18 labels on the same detected crops. The first score is detector confidence and the second is cosine similarity to a class prototype. [Prediction boxes and scores](results/gtx1060/demo.json)

![Reference boxes, YOLO detections and few-shot labels on frame FLIR 09488](results/gtx1060/demo.png)

Run the preview after preparing the dataset and training the GTX 1060 model. The support manifest contains the ten labeled training crops per class used to build the prototypes for this example.

```cmd
python -m thermal_road.demo --data data/flir --image data/flir/images/test/FLIR_09488_PreviewData.jpeg --weights runs/detector_gpu/train/weights/best.pt --support results/demo_support.json --output results/gtx1060/demo.png --boxes-only
```

The coordinate grid shows each box in its original frame position. The default drawing mode overlays the same predictions on the thermal image.

### Few-shot thermal classification

Balanced accuracy on 8,514 held-out object crops, shown as mean ± sample standard deviation over 30 support draws. Both feature extractors used the same reference boxes and support examples.

| Feature extractor | 1 shot | 5 shots | 10 shots |
| --- | ---: | ---: | ---: |
| OpenCV HOG | 57.50 ± 10.87% | 68.95 ± 2.97% | 69.26 ± 4.34% |
| Frozen ResNet-18 | 51.84 ± 11.01% | 67.09 ± 6.01% | **71.90 ± 3.62%** |

![Balanced accuracy at one, five and ten examples per class](results/fewshot_accuracy.png)

HOG led with one and five support examples per class. ResNet-18 achieved the highest mean at ten. Bicycle was the hardest class for both methods. It accounted for 359 test crops and had mean 10-shot recall of about 39% with HOG and 57% with ResNet-18. [10-shot confusion matrix](results/fewshot_confusion.png) · [episode scores](results/episode_scores.csv)

### Thermal object detection

YOLOv8n reached **46.28% mAP50** and **23.83% mAP50–95** on 1,013 held-out thermal frames.

| Class | Test boxes | AP50 | AP50–95 |
| --- | ---: | ---: | ---: |
| Person | 4,106 | 52.01% | 22.91% |
| Car | 4,123 | 71.83% | 43.46% |
| Bicycle | 359 | 14.99% | 5.12% |

![Mean average precision over eight validation epochs](results/detection_learning_curve.png)

Cars had the highest AP. Bicycles had the lowest AP in this run. In test frame FLIR_09354 the detector matched the two cars and the person at the demo confidence threshold of 0.25 and missed the bicycle next to the person. In FLIR_09488 the detector matched at least one object of each class, and the few-shot classifier relabeled the detected bicycle crop as a car. [Held-out metrics](results/detection_metrics.json) · [Training log](results/detector_training.csv)

### GTX 1060 benchmark on Windows

The GPU run fine-tuned YOLOv8n on the same 1,024 training frames at 384 pixels with batch size 8. Eight epochs took approximately 4 minutes and 23 seconds on an NVIDIA GeForce GTX 1060 (6 GB) with PyTorch 2.7.1 and CUDA 11.8. The evaluation on 1,013 held-out thermal frames with 8,588 labeled objects reached **45.91% mAP50** and **23.80% mAP50–95**. [Held-out metrics](results/gtx1060/detection_metrics.json) · [Training log](results/gtx1060/detector_training.csv)

| Class | AP50 | AP50–95 |
| --- | ---: | ---: |
| Person | 52.1% | 23.3% |
| Car | 70.9% | 42.8% |
| Bicycle | 14.8% | 5.29% |

## Experimental protocol

| Split | Thermal frames | Person boxes | Car boxes | Bicycle boxes |
| --- | ---: | ---: | ---: | ---: |
| Detector train and few-shot support pool | 1,024 | 2,173 | 5,474 | 507 |
| Detector validation | 297 | 656 | 1,112 | 477 |
| Held-out test | 1,013 | 4,106 | 4,123 | 359 |

- **Data.** The pipeline reads single-channel thermal JPEGs and VOC boxes from FLIR-Aligned. It reserves the published validation split as the test set. Internal detector validation uses eight blocks of 64 source frame IDs drawn from published training, with an eight-ID guard. Train candidates are sampled with seed 42. The preparation checks for byte-identical and perceptually near-identical frames across splits and removes three exact duplicate boxes from the published test annotations. Numeric blocks are a proxy for capture sequences. [Split record](results/dataset_summary.json)
- **Few-shot.** Crop each reference box whose width and height are at least 12 original pixels. Preserve its aspect ratio, pad with edge pixels and extract either HOG or frozen ImageNet ResNet-18 features. Average unit-length support embeddings for each class and predict by cosine similarity to the resulting prototypes. Each draw uses different source frames within a class and nested 1-, 5- and 10-shot subsets. The 30 draws share the same held-out queries. Balanced accuracy averages recall over the three classes. [Classifier summary](results/fewshot_summary.json) · [Prototype classifier reference](https://proceedings.neurips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)
- **Detection.** Fine-tune a COCO-pretrained YOLOv8n for eight epochs at 384 pixels with the backbone weights frozen. Select the checkpoint on internal validation and evaluate it on all 1,013 held-out thermal frames. YOLO is trained with annotations for the three target classes.
- **Combined demo.** Use YOLO's proposals as crops for the 10-shot ResNet-18 classifier from a fixed support draw. The overlay displays detector confidence and prototype cosine similarity. The few-shot benchmark uses reference boxes and measures classification under a fixed three-class scope. The demo shows what happens when the same classifier receives predicted crops.

## Reproduce on Windows CMD

Use 64-bit Python 3.12. The reference experiment ran on CPU with PyTorch 2.7.1, TorchVision 0.22.1 and Ultralytics 8.3.228.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

For a GeForce GTX 1060 with a compatible NVIDIA driver, install the CUDA 11.8 wheels and run a small CUDA operation to verify the setup.

```cmd
nvidia-smi
python -m pip install "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" --index-url https://download.pytorch.org/whl/cu118
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.ones(2, device='cuda:0').sum().item())"
```

For a CPU installation, use the CPU wheels.

```cmd
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the project dependencies after selecting the PyTorch build.

```cmd
python -m pip install -r requirements.txt
```

The few-shot ResNet, detector training and evaluation, and demo print the selected device at startup. They select CUDA when PyTorch can access it and use the CPU otherwise. To reproduce the CPU reference, pass `--device cpu`. For a run that requires CUDA, pass `--device cuda:0`.

Download the authors' `aligned.zip` and place it in the repository root. The archive is 1.36 GB and its SHA-256 is `1771794405fcbbb90a7d898845bfe551e3f3f52b5ffae7185a88cb8c356e74ff`. Third-party training data is obtained from its source. [Author release](https://github.com/CalayZhou/Multispectral-Pedestrian-Detection-Resource/issues/6) · [Author download](https://drive.google.com/file/d/1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y/view) · [Identical mirror](https://huggingface.co/datasets/jsonhash/FLIR_aligned/resolve/main/aligned.zip?download=true)

```cmd
python -m thermal_road.data --archive aligned.zip
python -m thermal_road.fewshot
curl.exe -fsSL "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt" -o yolov8n.pt
python -m thermal_road.detector train --model yolov8n.pt
python -m thermal_road.detector evaluate
python -m thermal_road.demo --data data/flir --image data/flir/images/test/FLIR_09488_PreviewData.jpeg
```

TorchVision fetches the ResNet-18 encoder weights on first use. New experiment files go to `runs/`. The command-line `--output` option can select a fresh directory for an additional run. The demo writes a PNG and machine-readable predictions. Re-run it with `FLIR_09354_PreviewData.jpeg` to see the missed bicycle described above.

To train and evaluate a GPU run in its own directory, start with a batch size of eight on the GTX 1060.

```cmd
python -m thermal_road.detector train --model yolov8n.pt --device cuda:0 --batch 8 --output runs/detector_gpu
python -m thermal_road.detector evaluate --device cuda:0 --batch 8 --output runs/detector_gpu --weights runs/detector_gpu/train/weights/best.pt
```

## Data and model references

- Thermal imagery and original annotations are from Teledyne FLIR ADAS. The aligned release is credited to Heng Zhang and colleagues. [Teledyne FLIR dataset](https://oem.flir.com/solutions/automotive/adas-dataset-form/) · [Aligned release](https://github.com/CalayZhou/Multispectral-Pedestrian-Detection-Resource/issues/6)
- The project uses TorchVision's ImageNet ResNet-18 weights and Ultralytics' COCO-trained YOLOv8n. [TorchVision weights](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
