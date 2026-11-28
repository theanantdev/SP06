<!-- @format -->

# Resistor Value Detection Using DSP and Deep Learning

**A signal-processing focused report on color band estimation, model inference, and AI fallback**

**Project Code:** SP06

**Author:** Anant Kumar

**Roll Number:** 23f3000375

**Submission Date:** 28-05-2026

**Instructor:** Vishal

## Abstract

Reading resistor values from color bands is a common task in electronics, but manual reading is slow and error-prone. This project builds a web-based system that reads resistor values from images using deep learning and DSP preprocessing. The pipeline detects the resistor, localizes color bands, normalizes lighting, estimates band colors in LAB space, and computes the resistance value with tolerance. A live-scan route supports real-time camera input, and an AI route uses Gemini for difficult images. The system is delivered as a Next.js frontend with a Flask backend and YOLO-based models. DSP steps improve robustness under uneven lighting and noisy camera frames, while the ML model provides fast band localization. The result is a practical tool for students and hobbyists that is accurate, fast, and easy to use.

## Introduction

This project is in the domain of image-based signal processing and computer vision. A resistor image is a visual signal where color bands encode digits, a multiplier, and tolerance. Real images have noise, reflections, and lighting bias, so raw RGB values are unreliable. The system combines DSP-based preprocessing with deep learning detection to stabilize the signal and make color estimation robust.

### Project Goal

To build a reliable resistor value estimator that works on desktop and mobile, supports 3 to 6 band resistors, and allows manual correction of results.

## Signal Processing Concepts

This section explains the DSP ideas used in the pipeline and the math behind them.

### Why DSP Matters Here

The resistor image is a noisy signal. Useful information exists mainly in band color and band edges, but the raw image also contains background clutter, lighting gradients, blur, and sensor noise. DSP helps by:

- reducing random noise,
- preserving band edges,
- improving local contrast,
- separating color information from brightness effects,
- and preparing cleaner input for the trained model.

### Image Filtering Pipeline

The pipeline uses a short but effective chain of filters.

#### Bilateral Filter

The bilateral filter smooths pixels while preserving edges. It is useful for resistor images because band boundaries should remain sharp while background noise is reduced. Unlike a normal Gaussian blur, the bilateral filter considers both spatial distance and color similarity, so it reduces noise without destroying the sharp transitions between bands.

Mathematically, the bilateral filter output at pixel $p$ is:

$$
I'(p)=\frac{1}{W_p}\sum_{q}\exp\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right)\exp\left(-\frac{\|I(p)-I(q)\|^2}{2\sigma_r^2}\right)I(q)
$$

Python example (edge-preserving denoise using OpenCV):

```python
denoised = cv2.bilateralFilter(img, d=7, sigmaColor=60, sigmaSpace=60)
```

#### Median Statistics for Band Color

For each detected band, we use the median color in LAB space instead of the mean. The median is robust to outliers like glare or background leakage. If $\mathbf{v}_1,\dots,\mathbf{v}_N$ are LAB samples in a band region, then:

$$
	ilde{\mathbf{v}}=\text{median}(\mathbf{v}_1,\dots,\mathbf{v}_N)
$$

Python example (median in LAB for a band patch):

```python
lab = cv2.cvtColor(band_patch, cv2.COLOR_BGR2LAB)
median_lab = np.median(lab.reshape(-1, 3), axis=0)
```

#### CLAHE

Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied to improve local contrast. It is especially useful when the resistor is under uneven lighting. Instead of stretching the entire histogram globally, CLAHE enhances smaller regions and avoids over-amplifying noise.

#### White Balance (Gray World)

Each color channel is scaled so the average color becomes neutral gray. If $\mu_c$ is the mean of channel $c$ and $\mu_{gray}$ is the average of all channels, then:

$$
s_c=\frac{\mu_{gray}}{\mu_c+\epsilon},\quad I'_c=\text{clip}(I_c\cdot s_c)
$$

This reduces lighting color bias before color matching.

Python example (gray-world white balance):

```python
mean_bgr = img.reshape(-1, 3).mean(axis=0)
scale = mean_bgr.mean() / (mean_bgr + 1e-6)
balanced = np.clip(img * scale, 0, 255).astype(np.uint8)
```

### Color Spaces

RGB is not ideal for direct color matching because it does not reflect perceptual similarity well. The project therefore uses LAB space when comparing measured band colors against reference colors. LAB is more perceptually uniform, so Euclidean distance is more meaningful.

$$
\Delta = \lVert C_{measured} - C_{reference} \rVert_2
$$

where $C$ is the LAB color vector. The smallest distance determines the most likely resistor color.

Python example (LAB distance matching):

```python
diff = np.linalg.norm(measured_lab - ref_lab)
best = min(refs, key=lambda r: np.linalg.norm(measured_lab - refs[r]))
```

### Illumination Normalization

To reduce lighting effects, the pipeline normalizes brightness using channel-level adjustment and local contrast enhancement. This matters because shadows and highlights can shift the apparent color of a resistor band even when the underlying physical color is correct.

## Dataset and Model Training

This section explains the dataset and training strategy used for the detection models.

### Dataset Organization

The dataset is stored under `ml/Band-Detection-2`. It contains annotated images for resistor body detection and color band localization. Training quality depends on clean labels and diverse lighting conditions.

### Annotation Strategy

The dataset includes:

- centered and off-center resistors,
- different resistor orientations,
- varying lighting conditions,
- clean examples and difficult examples,
- band labels that preserve the left-to-right order.

### Augmentation

Augmentation is required because real camera images vary. Used augmentations include:

- brightness and contrast shifts,
- slight rotations and crops,
- blur and noise injection,
- small color jitter,
- resizing and aspect variation.

These augmentations improve generalization and make the model less sensitive to camera conditions.

### Model Architecture

The project uses a two-stage approach:

1. A cropper/detector to locate the resistor body.
2. A band detector or segmenter to identify the color bands inside the crop.

A YOLO-style model is suitable for the first stage because it is fast and practical for real-time use. For the second stage, a segmentation-aware model helps when bands are narrow or partially blurred.

### Training Objective

The detector is trained to maximize bounding box or mask accuracy. For band recognition, training emphasizes correct band order because decoding depends on sequence, not just detection.

### Evaluation

The model is evaluated using:

- detection accuracy for the resistor crop,
- IoU for band localization,
- band order correctness,
- and end-to-end resistor value accuracy.

## Color Decoding and Resistance Computation

Once the bands are detected, the system converts them into a numeric resistor value.

### Standard Rules

For 3-band and 4-band resistors:

$$
R = (10d_1 + d_2) \times m
$$

For 5-band and 6-band resistors:

$$
R = (100d_1 + 10d_2 + d_3) \times m
$$

where $d_i$ are the significant digits and $m$ is the multiplier.

### Tolerance and Temperature Coefficient

The final band gives the tolerance, and in 6-band resistors the last band can also encode the temperature coefficient. This makes the output more complete and useful for electronics work.

## Gemini AI Integration

Gemini is used when the image is ambiguous or when a second semantic interpretation is helpful.

### Why Gemini

Classical filtering and trained detectors are strong at geometry and color localization, but they can still struggle when the resistor is partially occluded, blurred, or poorly lit. Gemini provides a higher-level interpretation layer that can reason over the cropped resistor image.

### Prompt Design

The prompt is designed to be strict and structured:

- return JSON only,
- read bands from left to right,
- output band count and color list,
- include resistor value, tolerance, and confidence,
- mention uncertainty if the image is ambiguous.

### Fallback Logic

If Gemini is not available or the output is incomplete, the backend falls back to local analysis. This makes the system robust and prevents a hard failure when the API is unavailable.

## Implementation

The system is split into a frontend and backend.

### Frontend

The frontend uses Next.js, TypeScript, and Tailwind CSS. It includes:

- a manual calculator,
- a live camera scanner,
- an AI-assisted upload/capture page,
- and a homepage containing the project report.

### Backend

The backend uses Flask and Python. It provides routes for direct resistor computation, live-scan processing, and Gemini-assisted analysis. Images are transferred as base64 strings in JSON.

## Results and Discussion

The manual calculator gives exact values when the input colors are correct. The live scanner is useful for quick inspections, but its quality depends on lighting and camera stability. The Gemini-assisted pipeline improves interpretation when the physical image is not clean enough for pure rule-based decoding.

The most important observation is that the DSP steps significantly improve the downstream pipeline. Better preprocessing means better band detection, and better band detection means more reliable resistance decoding.

### Limitations

The main limitations are reflections, low contrast, image blur, and the fact that AI output can still vary. Manual correction remains necessary in some cases.

## Conclusion and Future Work

This project combines signal processing, model training, and Gemini AI into one resistor analysis platform. The strongest design choice is the layered pipeline: filtering first, model inference second, and Gemini interpretation as a fallback or enhancement.

Future work can include better training data, improved band segmentation, offline fallback models, and a downloadable PDF report flow.

## Annexure

### Video Demonstration

Add the final demo link here.

### Source Code

Add the repository or ZIP link here.

## References

- A. V. Oppenheim and R. W. Schafer, _Discrete-Time Signal Processing_, 3rd ed., Pearson, 2010.
- J. G. Proakis and D. G. Manolakis, _Digital Signal Processing: Principles, Algorithms, and Applications_, 4th ed., Pearson, 2007.
- OpenCV Documentation: https://docs.opencv.org/
- Ultralytics YOLO Documentation: https://docs.ultralytics.com/
- Google Gemini API Documentation: https://ai.google.dev/
