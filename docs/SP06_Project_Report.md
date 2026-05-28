# Resistor Vision: AI-Assisted Resistor Value Estimation

**A Signal-Processing-focused report on image filtering, model training, and Gemini integration**

**Project Code:** SP06  
**Author:** [Your Full Name]  
**Roll Number:** [Your Roll No.]  
**Submission Date:** [DD-MM-YYYY]  
**Instructor:** [Instructor Name]

## Abstract
This report focuses on the signal-processing concepts, model training pipeline, and Gemini integration used in Resistor Vision. The project solves resistor color decoding with three workflows: manual calculator, live camera scan, and AI-assisted interpretation. The report explains the image filtering steps, dataset preparation, model training strategy, and the role of Gemini as a semantic fallback when classical and model-based analysis is uncertain.

## Introduction
Resistor Vision is a practical system for reading resistor color bands using a combination of classical digital signal processing, computer vision, and generative AI. The problem is inherently noisy: illumination changes, reflections, tiny labels, compression artifacts, and low-resolution camera input all make the useful signal difficult to isolate. That is why the project first applies image filtering and normalization, then uses trained models to localize resistor structures, and finally applies rule-based color decoding.

### Project Goal
The goal is to produce a resilient resistor value estimator that works on desktop and mobile devices, supports multiple band formats, and gives users the option to manually correct any automatic result.

## Signal Processing Concepts
This chapter explains the DSP ideas used throughout the pipeline.

### Why DSP Matters Here
The resistor image is a noisy signal. Useful information exists mainly in color transitions and band geometry, but the raw image also contains background clutter, lighting gradients, blur, and sensor noise. DSP helps by:

- reducing random noise,
- preserving band edges,
- improving local contrast,
- separating color information from brightness effects,
- and preparing cleaner input for the trained model.

### Image Filtering Pipeline
The pipeline uses a small but effective chain of filters.

#### Bilateral Filter
The bilateral filter smooths pixels while preserving edges. It is useful for resistor images because band boundaries should remain sharp while background noise is reduced. Unlike a normal Gaussian blur, the bilateral filter considers both spatial distance and color similarity, so it reduces noise without destroying the sharp transitions between bands.

#### Median Filter
The median filter removes impulse noise and scattered bright/dark pixels. It is helpful for images captured from low-end cameras or compressed frames where isolated noisy pixels can disrupt color estimation.

#### CLAHE
Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied to improve local contrast. It is especially useful when the resistor is under uneven lighting. Instead of stretching the entire histogram globally, CLAHE enhances smaller regions and avoids over-amplifying noise.

#### Sharpening
After denoising, mild sharpening helps restore the visual prominence of band edges. This makes band separation easier for the detector and improves the precision of the color sampling step.

### Color Spaces
RGB is not ideal for direct color matching because it does not reflect perceptual similarity well. The project therefore uses LAB space when comparing measured band colors against reference colors. LAB is more perceptually uniform, so Euclidean distance is more meaningful there.

$$
\Delta = \lVert C_{measured} - C_{reference} \rVert_2
$$

where $C$ is the LAB color vector. The smallest distance determines the most likely resistor color.

### Illumination Normalization
To reduce lighting effects, the pipeline normalizes brightness using channel-level adjustment and local contrast enhancement. This matters because shadows and highlights can shift the apparent color of a resistor band even when the underlying physical color is correct.

## Dataset and Model Training
This chapter explains how the detection models were trained and why that matters for the final result.

### Dataset Organization
The local dataset is stored under `ml/Band-Detection-2`. It contains annotated resistor images for training body detection and band localization. Training quality depends heavily on clean annotations and good dataset diversity.

### Annotation Strategy
The dataset should include:

- centered and off-center resistors,
- different resistor orientations,
- varying lighting conditions,
- clean examples and difficult examples,
- band labels that preserve the left-to-right order.

### Augmentation
The training pipeline benefits from augmentation because real camera images vary significantly. Useful augmentations include:

- brightness and contrast shifts,
- slight rotations and crops,
- blur and noise injection,
- small color jitter,
- resizing and aspect variation.

These augmentations improve generalization and make the model less sensitive to camera conditions.

### Model Architecture
The project uses a two-stage approach:

1. a cropper/detector to locate the resistor body,
2. a band detector or segmenter to identify the color bands inside the crop.

A YOLO-style model is suitable for the first stage because it is fast and practical for real-time use. For the second stage, a segmentation-aware model helps when bands are narrow or partially blurred.

### Training Objective
The detector is trained to maximize bounding box or mask accuracy. For band recognition, training emphasizes the correct ordering of the bands because resistor decoding depends on sequence, not just detection.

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
- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010.
- J. G. Proakis and D. G. Manolakis, *Digital Signal Processing: Principles, Algorithms, and Applications*, 4th ed., Pearson, 2007.
- OpenCV Documentation: https://docs.opencv.org/
- Ultralytics YOLO Documentation: https://docs.ultralytics.com/
- Google Gemini API Documentation: https://ai.google.dev/
