import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from Model import DeepSVDDSoftBoundary
from Dataset import FlareObsDataset


CLASSES = ['normal', 'weak anomalies', 'moderate anomalies', 'strong anomalies', 'extreme anomalies']
BOUNDS = [-1,0, 1, 4, 9, np.inf]


def mahalanobis_score(z, mu, cov_inv):
    delta = z - mu
    return np.sqrt(delta.T @ cov_inv @ delta)


def make_predictions(files_path, source='Kepler', smooth=False):

    dataset = FlareObsDataset(files_path, smooth=smooth, instrument=source)
    
    data_loader = DataLoader(dataset, batch_size=64)

    script_path = os.path.realpath(os.path.dirname(__file__))
    
    model = DeepSVDDSoftBoundary.load_from_checkpoint(
        os.path.join(script_path, 'weights/weights.ckpt')
    )

    mu = np.load(
        os.path.join(script_path, 'weights/mu.npy'), 
        mmap_mode='r'
    )
    
    cov_inv = np.load(
        os.path.join(script_path, 'weights/cov_inv.npy'), 
        mmap_mode='r'
    )
    
    threshold = np.load(
        os.path.join(script_path, 'weights/threshold.npy'), 
        mmap_mode='r'
    )

    
    trainer = pl.Trainer(logger=False, enable_checkpointing=False)
    losses = trainer.predict(model=model, dataloaders=data_loader)
    losses = [loss[1] for loss in losses]
    losses = torch.cat(losses)
    losses = losses.detach().numpy()

    losses = np.array([mahalanobis_score(z, mu, cov_inv) for z in losses])

    criterion = (losses**2 - threshold**2) / threshold**2

    classes = len(criterion) * ['None']
    # classes = np.array(classes)
    for i in range(len(classes)):
        crit = criterion[i]
        for left, right, an_class in zip(BOUNDS[:-1], BOUNDS[1:], CLASSES):
            if (crit >= left) & (crit < right):
                classes[i] = an_class


    # Absolute paths
    abs_files = [os.path.abspath(p) for p in dataset.files]

    figs = []
    for path in dataset.files:
        flare = dataset.read_flare_by_path(path)
        flare = dataset.resample(flare)
        figs.append(flare)
    

    df = pd.DataFrame(
        {
            'Files': [os.path.basename(p) for p in abs_files],
            'crit': criterion,
            'path': abs_files,
            'class': classes,
            'Figs': figs
        }
    )

    return df