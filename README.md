# Flare Anomaly Index (FLAI)

A machine learning tool for detecting **anomalous flare light curves** in time-series data. 

Each flare light curve is assigned a **Flare Anomaly Index (FLAI)**, a score derived from a tail probability model that quantifies its deviation from a learned model of **normal flare evolution**. These scores can be mapped to anomaly classes for interpretation.

The detector may be used to identify unusual flare events, such as **quasi-periodic pulsations (QPPs)** or complex flare structures.

This repository includes a **Streamlit application** for the interactive analysis of flare datasets.


## Table of Contents
- [Overview](#overview)
- [Method](#method)
- [FLAI Anomaly Classes](#flai-anomaly-classes)
- [Training Dataset](#training-dataset)
- [How to Set Up and Run the Application](#how-to-set-up-and-run-the-application)
- [Contributing](#contributing)
- [Acknowledgements](#acknowledgements)
- [License](#license)


## Overview

Solar and stellar flares often exhibit complex temporal variability. The automatic identification of events with unusual behaviour in observational datasets is challenging, and this difficulty increases as dataset sizes continue to grow.

Instead of classifying flares, this project uses **anomaly detection**:

1. A neural network is trained exclusively on **normal flare light curves**,
2. The network learns the statistical structure of normal light curves,
3. Flares that deviate from this distribution are flagged as **anomalies**.

The strength of the anomaly is quantified by the **FLAI**.


## Method

This model is based on **Deep Support Vector Data Description (Deep SVDD)** (Ruff et al. 2018).

A **Fully Convolutional Network (FCN)** is used as a feature extractor. During training, the network learns to map normal flare light curves into a compact region of feature space. The distance $d_{\text{thr}}$ defines the radius of a **hypersphere in the learned feature space** that contains 90% of the mapped normal flare light curves from the training data.

The anomaly detector models the tail probability that a normal flare light curve is mapped to a distance greater than or equal to $d$ from the centre of this hypersphere in the learned feature space. The tail ($d > d_{\text{thr}}$) of this distribution is modelled using a **generalised Pareto distribution (GPD)**:

$$
P_{\text{tail}} = P(Y > y) = \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}
$$

where $y = d - d_{\text{thr}}$, $\xi$ and $\beta$ are the shape and scale parameters of the GPD.

The **FLAI** is then defined as:

$$
\text{FLAI} =
\begin{cases}
0, & d \le d_{\text{thr}} \\
1 - P_{\text{tail}}. & d > d_{\text{thr}}
\end{cases}
$$


## FLAI Anomaly Classes

Flares are grouped into anomaly classes according to their FLAI value:

| Class | Description        | FLAI range    |
| ----- | ------------------ | ------------- |
| ND    | Normal data        | 0.0 ≤ FLAI < 0.5 |
| WA    | Weak anomalies     | 0.5 ≤ FLAI < 0.95|
| SA    | Strong anomalies   | 0.95 ≤ FLAI|


## Training Dataset

The model is trained on a synthetic flare dataset originally developed for QPP detection.

The original dataset contains **90,000 synthetic flare light curves** generated using the following analytical flare models:

- Davenport et al. (2014), 
- Gryciuk et al. (2017), 
- Broomhall et al. (2019).

For the anomaly detector:

- Only the **45,000 flare light curves without QPPs (normal data)** from the original dataset are used.
- These 45,000 light curves are split into **train / validation / test subsets (80/10/10)**.
- **White and red noise** with noise-to-signal ratios between **0.01 and 0.1** is added to flare light curves.
- This noise is added dynamically during training, so that the model is exposed to new realisations at each epoch, improving generalisation.


## How to Set Up and Run the Application

To install and launch the **FLAI** app, follow the steps below. These instructions assume you have **Anaconda or Miniconda (v24.1.2 or later)** installed.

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
   *(If you downloaded the ZIP, the folder might be named `FLAI-main` instead.)*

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
   Upload a folder containing your flare `.csv` files or select the **Test data** folder for an example dataset. Click Detect to compute the FLAI scores for all flares. You can view the flare light curves, filter flares by anomaly class, and download the results as a CSV file for further analysis.


## Contributing
We welcome contributions! If you spot a bug, have a feature suggestion, or want to improve the code or documentation, feel free to open an issue or submit a pull request.

## Acknowledgements
The work is supported by STFC Grant ST/X000915/1 and Latvian Science Council Grant lzp-2024/1-0023.

## License
This project is licensed under the Apache 2.0. License - see the [LICENSE.md](./LICENSE) file for details.
