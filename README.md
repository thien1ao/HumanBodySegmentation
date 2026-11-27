# Human Body Mesh Segmentation using DiffusionNet

<p align="center">
  <img src="assets/samples.png" alt="Ground-truth segmentations from the training set" height="600">
</p>

## Abstract
Inspired by MeshCNN, this project uses a DiffusionNet-like architecture for 8-part human body segmentation on 3D meshes. By leveraging Heat Kernel Signature features and Laplace-Bertrami operator, the model achieves 88.1% face accuracy and 79.9% mean IoU on the SHREC'07 benchmark.

## Repository Structure

```
HumanBodySegmentation/
├── python_scripts/
│   ├── data.py        <- Mesh loading, normalization, edge-to-face labels
│   ├── features.py    <- Laplace–Beltrami operatir and Heat Kernel Signature
│   ├── model.py       <- main model
│   ├── train.py       <- Training loop 
│   ├── evaluate.py    <- Confusion matrix, IoU
│   └── plotting.py    <- Visualization utilities
├── notebooks/
│   └── main.ipynb     <- End-to-end pipeline
├── assets/            <- assets for README
├── human_seg/         <- Data
└── model.pt           <- trained model
```

## Methodology

![Pipeline](assets/pipeline.png)

## Results

<p align="center">
  <img src="https://img.shields.io/badge/Face%20Accuracy-88.1%25-2ea44f?style=for-the-badge" alt="Face accuracy 88.1%">
  <img src="https://img.shields.io/badge/Mean%20IoU-79.9%25-1f6feb?style=for-the-badge" alt="Mean IoU 79.9%">
  <img src="https://img.shields.io/badge/Test%20Set-SHREC%2707%20%C2%B7%2018%20meshes-6e7781?style=for-the-badge" alt="Test set SHREC'07, 18 meshes">
</p>

### Predictions

<p align="center">
  <img src="assets/predictions/shrec__1_prediction.png" alt="Prediction on SHREC'07 mesh 1" width="100%">
</p>

<details>
<summary><b>More examples</b></summary>
<br>
<p align="center">
  <img src="assets/predictions/shrec__10_prediction.png" alt="Prediction on SHREC'07 mesh 10" width="100%">
  <img src="assets/predictions/shrec__11_prediction.png" alt="Prediction on SHREC'07 mesh 11" width="100%">
</p>
</details>

### Per-class IoU

<div align="center">

| <img src="https://img.shields.io/badge/Head-CC4D4D?style=flat-square"> | <img src="https://img.shields.io/badge/Hand-4DB34D?style=flat-square"> | <img src="https://img.shields.io/badge/Forearm-4D73E6?style=flat-square"> | <img src="https://img.shields.io/badge/Upper%20Arm-F2BF33?style=flat-square"> | <img src="https://img.shields.io/badge/Torso-B359D9?style=flat-square"> | <img src="https://img.shields.io/badge/Thigh-33CCCC?style=flat-square"> | <img src="https://img.shields.io/badge/Shin-F28C26?style=flat-square"> | <img src="https://img.shields.io/badge/Foot-999999?style=flat-square"> | **Mean** |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 75.8 | 84.7 | 84.0 | 69.6 | 82.3 | 75.7 | 82.5 | 84.8 | **79.9** |

</div>

### Training curves

<p align="center">
  <img src="assets/history.png" alt="Training and test loss/accuracy" width="100%">
</p>



### Error analysis

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/confusion_matrix.png" alt="Confusion matrix" width="100%">
    </td>
    <td width="50%">
      <p>The confusion matrix is <b>row-normalized and area-weighted</b>. Almost all errors fall at boundaries between parts that touch:</p>
      <table>
        <tr><th>True → Predicted</th>
        <tr><td>thigh → torso</td>
        <tr><td>upper arm → torso</td>
        <tr><td>foot → shin</td>
        <tr><td>hand → forearm</td>
        <tr><td>head → torso</td>
      </table>
  </tr>
</table>
