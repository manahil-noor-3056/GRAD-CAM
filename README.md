# GRAD-CAM

# CIFAR-10 Image Classifier with Grad-CAM

A convolutional neural network (CNN) trained **from scratch** in PyTorch to classify 32×32 colour images into the 10 CIFAR-10 classes. The project includes model evaluation, **Grad-CAM** explanations of the model's predictions, a Streamlit web app, and live demos that run on a laptop screen or webcam.

**Test accuracy: 82%** (10,000 test images) · **Validation accuracy: 82.4%**

## Features

- CNN built and trained from scratch (about 392,000 parameters, no pretrained weights)
- Train, validation and test split with a fixed random seed
- Evaluation with accuracy, precision, recall, F1 and a confusion matrix
- Grad-CAM heatmaps for correct and wrong predictions
- Streamlit website: upload an image and see the top 3 predictions
- Live screen detector and live webcam detector with a Grad-CAM heatmap

## Results

| Class      | Precision | Recall | F1   |
| ---------- | --------- | ------ | ---- |
| airplane   | 0.78      | 0.90   | 0.84 |
| automobile | 0.93      | 0.89   | 0.91 |
| bird       | 0.80      | 0.69   | 0.75 |
| cat        | 0.74      | 0.60   | 0.66 |
| deer       | 0.74      | 0.88   | 0.80 |
| dog        | 0.75      | 0.76   | 0.75 |
| frog       | 0.87      | 0.87   | 0.87 |
| horse      | 0.86      | 0.87   | 0.87 |
| ship       | 0.94      | 0.83   | 0.88 |
| truck      | 0.82      | 0.93   | 0.87 |

Overall test accuracy is 0.82. Cat is the hardest class (F1 0.66), mostly confused with dog. Automobile is the easiest (F1 0.91).

**Training curves**

![Training curves](cifar-project/reports/curves.png)

Training and validation curves stay close together, so the model does not overfit badly.

**Confusion matrix**

![Confusion matrix](reports/confusion_matrix.png)

The most common mistakes are cat predicted as dog (137) and dog as cat (107), ship as airplane (93), bird as deer (84), and automobile as truck (83).

## Grad-CAM

Grad-CAM shows which regions of an image influenced the model's prediction. Red marks the regions that mattered most.

**Correct predictions**

![Grad-CAM on correct predictions](reports/gradcam.png)

**Wrong predictions**

![Grad-CAM on wrong predictions](reports/gradcam_wrong.png)

In the wrong predictions the model often reacts to unusual views (close-ups, an old photograph) or to a background that resembles another class, such as green water for a frog or grass for a deer. This is based on six examples, so it suggests reasons and does not prove them.

## Model

CIFARNet has four convolutional blocks followed by a classifier head.

| Stage   | Layers                                      | Output (channels × height × width) |
| ------- | ------------------------------------------- | ---------------------------------- |
| Input   | Normalised RGB image                        | 3 × 32 × 32                        |
| Block 1 | Conv 3×3, BatchNorm, ReLU, MaxPool          | 32 × 16 × 16                       |
| Block 2 | Conv 3×3, BatchNorm, ReLU, MaxPool          | 64 × 8 × 8                         |
| Block 3 | Conv 3×3, BatchNorm, ReLU, MaxPool          | 128 × 4 × 4                        |
| Block 4 | Conv 3×3, BatchNorm, ReLU, MaxPool          | 256 × 2 × 2                        |
| Head    | Global average pooling, Dropout 0.4, Linear | 10 class scores                    |

**Training setup:** cross-entropy loss, Adam optimizer (learning rate 0.001), batch size 128, 20 epochs, best checkpoint chosen by validation accuracy. Training used augmentation (random crop with padding, horizontal flip) and took about 20 to 30 minutes on a CPU-only laptop.

**Data:** 45,000 training images, 5,000 validation images (a seeded random subset of the official training set) and the official 10,000 test images.

## Project structure

```
cifar-project/
├── src/
│   ├── data.py            # data loading, split, transforms
│   ├── model.py           # CIFARNet
│   └── gradcam.py         # Grad-CAM function
├── app/
│   └── app.py             # Streamlit website
├── models/
│   ├── best_model.pth     # trained weights
│   └── class_names.json   # class order
├── reports/               # curves, confusion matrix, Grad-CAM figures
├── train.py               # train the model
├── evaluate.py            # test-set evaluation
├── gradcam-demo.py        # Grad-CAM on test images
├── gradcam_wrong.py       # Grad-CAM on misclassified images
├── screen_demo.py         # live screen detector
├── webcam_demo.py         # live webcam detector with Grad-CAM
├── webcam_imagenet.py     # webcam demo with a pretrained ResNet18 (1,000 classes)
└── README.md
```

The `data/` folder (the CIFAR-10 download) is created automatically on the first run and is not stored in the repository.

## Setup

Requires Python 3 (tested on Windows with Python 3.14).

```
pip install torch torchvision matplotlib scikit-learn streamlit pillow mss opencv-python
```

On Windows, use `py -m pip install ...` and `py` instead of `python` if the `python` command is not found.

## Usage

Run all commands from inside the `cifar-project` folder.

| Task                                                  | Command                     |
| ----------------------------------------------------- | --------------------------- |
| Train the model (downloads CIFAR-10 on the first run) | `python train.py`           |
| Evaluate on the test set                              | `python evaluate.py`        |
| Grad-CAM on test images                               | `python gradcam-demo.py`    |
| Grad-CAM on wrong predictions                         | `python gradcam_wrong.py`   |
| Web app                                               | `streamlit run app/app.py`  |
| Live screen detector                                  | `python screen_demo.py`     |
| Live webcam detector                                  | `python webcam_demo.py`     |
| Webcam demo with pretrained ResNet18                  | `python webcam_imagenet.py` |

The trained model is included in `models/`, so you can run the app and the demos without training again. Press `q` in a demo window to quit.

## Limitations

- **Only 10 classes.** The model must pick one of the 10 CIFAR-10 classes for every input, so unrelated objects get a wrong label. The webcam and screen demos work best with a clear picture of one object that fills the view, for example a photo of a horse or a ship shown on a phone.
- **Tiny images.** Inputs are 32×32 pixels, so fine detail is lost and Grad-CAM maps are coarse.
- **Real-world photos are harder** than CIFAR-10 test images, so live accuracy is lower than 82%.
- **Single training run** with one random seed.

`webcam_imagenet.py` uses a pretrained ResNet18 from torchvision (trained on ImageNet by others, not by this project) to recognise about 1,000 object types in the live demo.

## Future work

- Fine-tune a pretrained network on the same data or on custom webcam photos (transfer learning)
- Try deeper networks, stronger augmentation and a learning-rate schedule
- Add an "unknown" option based on prediction confidence
- Host the Streamlit app online

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), 60,000 colour images of 32×32 pixels in 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
