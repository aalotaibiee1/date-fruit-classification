# Date Variety Classification Using Computer Vision and Deep Learning

**Final Project – Developing Computer Vision Systems**  
**Trainee:** Abdulrahman Khalid Alotaibi  
**Trainer:** Rand Barnawi  
**Date:** December 9, 2026

## 1. Project Overview

This project develops an image-classification system that automatically identifies the variety of a date fruit from an image. Five classification models were trained and compared using a dataset containing nine date varieties. The experiments include ImageNet-pretrained models using transfer learning and fine-tuning, as well as a custom CNN trained from scratch.

Given an image of a date, the system predicts the variety and returns a confidence score. The complete workflow covers dataset loading, preprocessing, data augmentation, model training, evaluation, ONNX export, and a live camera demonstration.

### Key Results

| Metric | Result |
|---|---:|
| Dataset size | 1,658 images |
| Number of classes | 9 |
| Correct test predictions | 245 / 249 |
| Best test accuracy | 98.4% |
| Best Macro F1-score | 0.986 |
| Best model | Fine-tuned ResNet18 |

The best-performing model was **ResNet18 fine-tuned by unfreezing the final `layer4` block and the classification layer**. It outperformed the frozen ResNet18 model by 11.9 percentage points in Macro F1-score.

## 2. Problem and Objective

Date varieties can differ in appearance, color, texture, quality, and market price. Manual identification may be slow and subjective, particularly for varieties with similar visual characteristics.

The objective is to build a fast and accurate automated system that classifies a date image into its correct variety, supporting sorting and variety verification while reducing reliance on manual judgment.

The system outputs:
- The predicted date variety.
- The prediction confidence score (Softmax).
- A live on-screen classification result through a camera demonstration.

## 3. Dataset

The project uses the **Date Fruit Image Dataset in Controlled Environment**, obtained from Kaggle. The images were captured under controlled conditions with a light background and consistent lighting.

- **Total images:** 1,658
- **Classes:** 9
- **Split:** approximately 70% training, 15% validation, and 15% testing
- **Training images:** 1,160
- **Validation images:** 249
- **Test images:** 249

### Class Distribution

| Date variety | Total | Train | Validation | Test | Class weight |
|---|---:|---:|---:|---:|---:|
| Ajwa | 175 | 122 | 27 | 26 | 1.06 |
| Galaxy | 190 | 133 | 29 | 28 | 0.97 |
| Medjool | 135 | 94 | 20 | 21 | 1.37 |
| Meneifi | 232 | 162 | 35 | 35 | 0.80 |
| Nabtat Ali | 177 | 124 | 26 | 27 | 1.04 |
| Rutab | 146 | 102 | 22 | 22 | 1.26 |
| Shaishe | 171 | 120 | 25 | 26 | 1.07 |
| Sokari | 264 | 185 | 40 | 39 | 0.70 |
| Sugaey | 168 | 118 | 25 | 25 | 1.09 |
| **Total** | **1,658** | **1,160** | **249** | **249** | — |

### Class Imbalance

The largest class contains 264 images and the smallest contains 135, giving a ratio of approximately 1.96:1. Class weights were calculated to give underrepresented classes greater influence in the loss function. These weights were applied when training the fine-tuned model.

## 4. Data Preprocessing and Augmentation

### Preprocessing

- Resize images to `256 × 256`, then crop to `224 × 224`.
- Use a center crop for validation and test images.
- Convert images to tensors.
- Normalize using ImageNet mean and standard deviation values to match the pretrained models.
- Set the random seed to `42` for reproducibility.
- Shuffle training images during each epoch while keeping validation and test ordering fixed.

### Data Augmentation

Augmentation was applied to training images only. Validation and test images were not augmented.

- Random crop.
- Random horizontal flip.
- Random rotation up to 15 degrees.
- Brightness adjustment with `Brightness = 0.3`.

## 5. Models and Training Configuration

Five models were compared using the same dataset and core training configuration: Adam optimizer, learning rate of `0.001`, batch size of `32`, and five epochs. The best epoch for each model was selected according to validation accuracy.

| Model | Training approach |
|---|---|
| Custom CNN | Built from scratch with three convolutional blocks (32, 64, and 128 channels) and Dropout of 0.3 |
| ResNet18 (frozen) | Transfer learning; all feature layers frozen and only the final classification layer trained |
| MobileNetV3-Small (frozen) | Transfer learning; only the final classification layer trained |
| EfficientNet-B0 (frozen) | Transfer learning; only the final classification layer trained |
| ResNet18 (fine-tuned) | Unfreeze `layer4` and the final classification layer; learning rate `0.0001`; class-weighted loss |

For the fine-tuned ResNet18, 8,398,345 of 11,181,129 parameters were trainable (75.11%).

## 6. Results and Evaluation

### Test Set Comparison

All models were evaluated on 249 previously unseen test images. Evaluation metrics included Accuracy, Precision, Recall, Macro F1-score, inference time per image, and model size.

| Model | Accuracy | Precision | Recall | Macro F1 | Inference time (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet18 (fine-tuned)** | **0.984** | **0.989** | **0.983** | **0.986** | **2.44** | **42.65** |
| EfficientNet-B0 (frozen) | 0.916 | 0.921 | 0.914 | 0.914 | 19.12 | 15.33 |
| ResNet18 (frozen) | 0.867 | 0.898 | 0.864 | 0.867 | 3.71 | 42.65 |
| MobileNetV3 (frozen) | 0.843 | 0.898 | 0.839 | 0.853 | 5.50 | 5.83 |
| Custom CNN | 0.430 | 0.314 | 0.406 | 0.306 | 0.75 | 0.36 |

Inference times were measured on one device. Small timing differences may be affected by runtime conditions and should not be interpreted as definitive hardware-independent differences.

### Best Model: Fine-tuned ResNet18

The fine-tuned ResNet18 achieved:
- **98.39% validation accuracy** in the fifth epoch.
- **98.4% test accuracy**.
- **0.986 Macro F1-score**.
- **245 correct predictions out of 249 test images**.

The training and validation curves remained close during the five epochs, with no clear indication of overfitting in this training run.

The confusion matrix showed that six classes had all their test images classified correctly: Ajwa, Medjool, Meneifi, Nabtat Ali, Rutab, and Sokari.

### Error Analysis

The model made four errors in the test set. The report identifies the following likely visual similarities:

| Actual class | Predicted class | Count | Possible reason |
|---|---|---:|---|
| Galaxy | Meneifi | 1 | Similar reddish-brown color and shape |
| Galaxy | Sokari | 1 | Similar skin color and texture |
| Shaishe | Sokari | 1 | Both have golden-brown color and wrinkled skin |
| Sugaey | Meneifi | 1 | Similar elongated shape and date color |

These explanations are visual interpretations, not findings from a dedicated experiment. The small number of errors is insufficient to establish a definite error pattern.

## 7. Model Selection and Practical Considerations

Fine-tuned ResNet18 is the recommended model in this project because it combines the highest accuracy and Macro F1-score with a low measured inference time. Its size is 42.65 MB, which was considered acceptable for modern smartphones in the report.

Fine-tuning substantially improved Macro F1 from 0.867 for frozen ResNet18 to 0.986. Unfreezing `layer4` allowed the model to adapt its learned features to date-fruit characteristics.

The Custom CNN was the smallest and fastest model in the comparison, but its 43% accuracy makes it unsuitable for this use case in its current form. EfficientNet-B0 achieved good accuracy and a moderate model size, but had the highest measured inference time in this experiment.

## 8. Deployment

### ONNX Export

The best model, fine-tuned ResNet18, was exported to:

`date_classifier.onnx`

The export uses:
- Dynamic batch dimension.
- ONNX opset version 17.

This allows the model to be run using ONNX Runtime without requiring PyTorch at inference time, across supported platforms and devices.

### Live Camera Demonstration

A prototype live-camera demonstration was developed using OpenCV. It:
1. Captures frames from the camera.
2. Converts the frame color format from BGR to RGB.
3. Applies the same preprocessing used for test images.
4. Runs inference using the model.
5. Displays the predicted class and confidence score on screen.

Press **Q** to stop the camera demonstration. The camera window is intended to run on a local computer with a camera; it does not run as a standard camera window inside Google Colab.

## 9. Technology Stack

| Area | Tools |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch, torchvision |
| Image processing and camera | PIL, OpenCV |
| Data processing and analysis | pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Dataset download | kagglehub (Kaggle) |
| Model deployment | ONNX, ONNX Runtime |
| Development environment | Google Colab, GitHub |

## 10. How to Run

1. Open the project notebook in Google Colab. GPU runtime is recommended.
2. Install the required packages by running the installation cell, or use:

```bash
pip install torch torchvision scikit-learn pandas matplotlib seaborn pillow tqdm kagglehub onnx onnxruntime opencv-python
```

3. Run the notebook cells in order. The dataset is downloaded from Kaggle through `kagglehub`.
4. After training and evaluation, the best model is exported as `date_classifier.onnx`.
5. To test the live camera demonstration, run its cell on a local computer with a camera and press `Q` to exit.

### Suggested Repository Structure

```text
date-classification/
├── notebooks/
│   └── project_notebook.ipynb
├── models/
│   └── date_classifier.onnx
├── docs/
│   └── workflow_diagram.png
├── images/
│   └── (project figures and screenshots)
├── requirements.txt
└── README.md
```

The filenames above describe the suggested repository layout. Add the notebook, exported model, workflow diagram, and other assets to the corresponding folders.

## 11. Future Improvements

- Expand the dataset to include more varieties, ripeness stages, backgrounds, and lighting conditions.
- Evaluate the model using images captured outside the controlled environment.
- Add more images for visually similar classes (Galaxy, Meneifi, Sokari, and Shaishe) and underrepresented classes.
- Train for more epochs with Early Stopping and evaluate unfreezing `layer3` as well.
- Fine-tune lightweight models such as MobileNetV3 and EfficientNet-B0 for a fairer comparison with ResNet18.
- Experiment with stronger augmentation methods such as MixUp and CutMix.
- Compare inference speed between PyTorch and ONNX Runtime.
- Apply quantization to reduce model size and improve mobile inference speed.
- Build a simple image-upload interface using Gradio or Streamlit.
- Extend the system to object detection (for example, YOLO) to identify multiple dates in one image.
- Add quality, size, and defect estimation alongside variety classification.
- Deploy the quantized model in a mobile application or on an edge device.

## 12. References

- **Dataset:** [Date Fruit Image Dataset in Controlled Environment – Kaggle](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment)
- **SDAIA Academy GitHub:** [https://github.com/SDAIAAcademy](https://github.com/SDAIAAcademy)

---

*Project report prepared as part of the Developing Computer Vision Systems program at SDAIA Academy.*
