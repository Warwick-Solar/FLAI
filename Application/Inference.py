import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from scipy.stats import genpareto
from Model import DeepSVDDSoftBoundary
from Dataset import FlareObsDataset


CLASSES = ['normal', 'weak anomalies',  'strong anomalies']
BOUNDS = [0, 0.5, 0.95, 1.0]

MODEL_PATH = {
     "model": 'weights/weights.ckpt',
}

MODEL_PARAMS = {
    "model": 'weights/pareto_params.npy',
}


def anomaly_p_score(d, threshold, shape, loc, scale):
        excess = d - threshold
        p_tail = genpareto.sf(excess, shape, loc=loc, scale=scale)
        return 1 - p_tail


def make_predictions(files_path, source='Kepler', smooth=False):

    dataset = FlareObsDataset(files_path, smooth=smooth, instrument=source)
    
    data_loader = DataLoader(dataset, batch_size=64)

    script_path = os.path.realpath(os.path.dirname(__file__))
    
    model = DeepSVDDSoftBoundary.load_from_checkpoint(
        os.path.join(script_path, MODEL_PATH["model"])
    )


    shape, loc, scale, threshold = np.load(
        os.path.join(script_path, MODEL_PARAMS["model"]),
        mmap_mode='r'
    )
    


    trainer = pl.Trainer(logger=False, enable_checkpointing=False)
    losses = trainer.predict(model=model, dataloaders=data_loader)
    losses = [loss[0] for loss in losses]
    losses = torch.cat(losses)
    losses = losses.detach().numpy()

    criterion = anomaly_p_score(np.sqrt(losses), threshold, shape, loc, scale)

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