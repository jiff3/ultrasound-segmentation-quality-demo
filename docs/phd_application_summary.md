# PhD Application Project Summary

## Motivation

Real-time ultrasound guidance increasingly depends on models that can segment anatomy and also communicate when their predictions may be unreliable. This project explores that idea in a compact, reproducible PyTorch and Streamlit demo for CAMUS-style 2D echocardiography segmentation.

## Dataset

The intended real dataset is CAMUS, an open large-scale 2D echocardiography dataset with annotated cardiac structures. The repository supports CAMUS-like NIfTI and MHD layouts for 2CH and 4CH views at ED and ES phases. To keep the public repository reproducible without distributing medical data, it also includes a synthetic CAMUS-like generator that creates ultrasound-style images and masks for smoke tests.

## ML Method

The segmentation model is a lightweight multi-class U-Net implemented in PyTorch. It predicts four classes: background, left ventricular cavity, left ventricular myocardium, and left atrium. The training pipeline uses patient-level splitting, robust image normalization, image/mask resizing, CrossEntropy plus multiclass Dice loss, validation metrics, checkpointing, calibration export, and example visualization.

## Quality Feedback Module

The feedback module provides heuristic real-time quality signals alongside the segmentation output. It computes mean foreground confidence from softmax probabilities, image contrast from robust percentiles, normalized entropy near the predicted boundary, foreground area ratio, and per-class area ratios. These signals are converted into structured feedback items such as low confidence, low contrast, uncertain boundary, or implausible predicted area.

## Streamlit Demo

The Streamlit interface allows a user to load a trained checkpoint, select an example from a discovered dataset, upload an image, run segmentation, view the original image, predicted mask, overlay, entropy heatmap, quality feedback cards, per-class area table, and Dice/IoU metrics when ground truth is available.

## Relevance to Ultrasound Research

The project demonstrates an end-to-end workflow that connects segmentation accuracy, uncertainty-aware feedback, data safety, reproducibility, and interactive inspection. This is relevant to research on ultrasound guidance, model reliability, human-AI interaction, and practical evaluation beyond aggregate accuracy metrics.

## Limitations and Future Improvements

The public smoke results use synthetic data and a very short training run, so they are a reproducibility check rather than a performance claim. The quality feedback thresholds are heuristic and not clinically validated. Future work includes rigorous CAMUS training and validation, calibration studies, temporal/video-aware feedback, more ultrasound-specific augmentation, and deployment-oriented model export.

## Disclaimer

This project is for educational and research demonstration only. It is not a medical device and is not validated for diagnosis, treatment, clinical decision-making, or real-time clinical use.
