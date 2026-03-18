# Flare anomaly index (FLAI)

A machine learning tool for detecting **anomalous flare light curves** in time-series data using a **Deep SVDD neural network**.

The model assigns each flare a **Flare Anomaly Index (FLAI)** that measures how strongly a flare deviates from a learned model of *normal flare evolution*. The detector can be used to identify unusual flare events, including candidates that may contain **quasi-periodic pulsations (QPPs)** or complex flare structures.

This repository also includes a **Streamlit application** for interactive analysis of flare datasets.

---

## Table of Contents
- [Overview](#overview)
- [Method](#method)
- [FLAI anomaly classes](#flai_anomaly_classes)
- [Training dataset](#training_dataset)
- [How to Set Up and Run the Application](#how_to_set_up_and_run_the_application)
- [Contributing](#contributing)
- [Acknowledgement](#acknowledgement)
- [License](#license)

---

## Overview

Solar and stellar flares often exhibit complex temporal variability. In large observational datasets it is difficult to automatically identify events with unusual behaviour.

Instead of directly classifying flares, this project uses **anomaly detection**:

1. A neural network is trained only on **normal flare profiles**
2. The network learns the statistical structure of these light curves
3. Flares that deviate from this distribution are flagged as **anomalies**

The strength of the anomaly is quantified by the **Flare Anomaly Index (FLAI)**.

---

## Method

The model is based on **Deep Support Vector Data Description (Deep SVDD)** (Ruff et al. 2018).

A **Fully Convolutional Network (FCN)** is used as a feature extractor. During training, the network learns to map normal flare light curves into a compact region of feature space.

Anomaly detection is then performed by measuring the distance of a new flare from this normal-data cluster.

To better quantify deviations from the cluster, we use the **Mahalanobis distance**, which accounts for correlations between feature dimensions:

$$
d_M = \sqrt{(\vec{f} - \vec{\mu})^\top \Sigma^{-1} (\vec{f} - \vec{\mu})}
$$

where:

- $\vec{f}$ is the feature vector of the flare,
- $\vec{\mu}$ is the mean vector of the training data,
- $\Sigma$ is the covariance matrix of the training data.

The **Flare Anomaly Index (FLAI)** is then defined as:

$$
\text{FLAI} = \frac{d_M^2 - d_{\text{thr}}^2}{d_{\text{thr}}^2}
$$

where $d_{\text{thr}}$ is the threshold distance determined from the 90th percentile of the normal training data.

A flare is considered more anomalous as its FLAI value increases.

---

## FLAI anomaly classes

Flares are grouped into anomaly classes according to their FLAI value:

| Class | Description        | FLAI range    |
| ----- | ------------------ | ------------- |
| ND    | Normal data        | −1 ≤ FLAI < 0 |
| WA    | Weak anomalies     | 0 ≤ FLAI < 1  |
| MA    | Moderate anomalies | 1 ≤ FLAI < 4  |
| SA    | Strong anomalies   | 4 ≤ FLAI < 9  |
| EA    | Extreme anomalies  | FLAI ≥ 9      |

Higher values indicate stronger deviations from normal flare behaviour.

---

## Training dataset

The model is trained on a synthetic flare dataset originally developed for QPP detection.

The dataset contains **90,000 synthetic flare light curves** generated using analytical flare models:

- Davenport (2014)
- Gryciuk et al. (2017)
- Broomhall et al. (2019)

Half of the dataset contains **quasi-periodic pulsations**, while the other half contains **flare trends only**.

For the anomaly detector:

- Only **flare trends without QPPs** are used as *normal data*.
- The dataset is split into **train / validation / test sets (80/10/10)**.

To improve generalisation, **white and red noise** are added dynamically during training with a noise-to-signal ratio between **0.01 and 0.2**.

---


## How to Set Up and Run the Application

To install and launch the **Kink Oscillation Detector** app, follow the steps below. These instructions assume you have **Anaconda or Miniconda (v24.1.2 or later)** installed.

> 💡 For Windows users: Please use the **Anaconda Prompt**, not the default Command Prompt or PowerShell.

### Installation (First-Time Setup)

1. **Clone or download this repository**:
   ```bash
   git clone https://github.com/Warwick-Solar/FLAI.git
   ```
   Or download the ZIP archive and extract it.

2. **Navigate to the project directory**:
   ```bash
   cd FLAI
   ```
   *(If you downloaded the ZIP, the folder might be named `Kink-Oscillation-Detector-main` instead.)*

3. **Create a new Conda environment**:
   ```bash
   conda env create -f ./Environment/env.yml
   ```

4. **Activate the environment**:
   ```bash
   conda activate flai
   ```

### Running the Application

5. **Start the Streamlit app**:
   ```bash
   streamlit run ./Application/app.py
   ```

6. **Open the app in your browser**:  
   If it doesn’t open automatically, go to:
   ```
   http://localhost:8501
   ```
   Or check the URL provided in your terminal.

7. **Use the interface to detect kink oscillations**:  
   Upload a folder containing your flare `.csv` files or select the **Test data** folder for an example dataset. Click Detect to compute the FLAI scores for all flares. You can view the flare profiles, filter flares by anomaly class, and download the results as a CSV file for further analysis.


## Contributing
We welcome contributions! If you spot a bug, have a feature suggestion, or want to improve the code or documentation, feel free to open an issue or submit a pull request.

## Acknowledgements
The work is supported by STFC Grant ST/X000915/1

## License
This project is licensed under the Apache 2.0. License - see the [LICENSE.md](./LICENSE) file for details
