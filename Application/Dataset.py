import os
import numpy as np
import pandas as pd 
from astropy.io import fits, ascii
import torch
from torch.utils.data import Dataset
from scipy.signal import medfilt, savgol_filter
from scipy.interpolate import CubicSpline
import numpy as np


class FlareDataset(Dataset):
    def __init__(self, labels_path, timeseries_dir, add_noise=False, sn=100, alias='flare'):
        self.labels = pd.read_csv(labels_path)
        self.timeseries = timeseries_dir
        self.add_noise = add_noise
        self.sn = sn
        self.alias = alias

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        id_flare, label = self.labels.iloc[idx]
        flare = self.read_flare(int(id_flare))
        
        return flare, torch.tensor(np.float32(label))
        
    def read_flare(self, id_flare):
        
        path = self.timeseries + self.alias + str(id_flare) + '.fits'
        
        # flare = np.loadtxt(path).astype(np.float32) 
        flare = np.array(list(zip(*fits.open(path)[1].data))[1])

        if self.add_noise:
            flare = self.noise(flare)

        flare = (flare - flare.mean()) / flare.std()  

        output = np.array([flare])
        
        return torch.reshape(torch.from_numpy(output).to(torch.float32), (1,len(flare)))

    def noise(self, flare):
        flare_amp = flare.max() - flare.min()

        if type(self.sn) is tuple:
            min_sn, max_sn = self.sn
            sig_to_noise = np.random.uniform(low=min_sn, high=max_sn)
        else:
            sig_to_noise = self.sn

        scale = flare_amp / sig_to_noise

        # generate white noise
        w_noise = np.random.normal(0, scale, len(flare))

        ###### add red noise ######
        #red noise parameters
        r = 0.9 + np.random.uniform(low=-0.09, high=0.09)
        r_noise = self.red_noise(scale, r, len(flare))

        return flare + w_noise + r_noise

        
    def detrend(self, flare, window=0.5, order=3):
        max_ind = np.argmax(flare)
        if max_ind > len(flare) - 10:
            max_ind = len(flare) - 10
        decay = flare[max_ind:].copy()
        tail = flare[:max_ind].copy()
        w = int(len(decay) * window)
        decay = decay - savgol_filter(decay, window_length=w, polyorder=order)
 
        w = int(len(tail) * window)
        if w > 10:
            tail = tail - savgol_filter(tail, window_length=w, polyorder=order)
        if max_ind > 0:
            y = np.concatenate([tail, decay])
        else:
            y = decay
            
        return y

    def red_noise(self, sd_red, r, npts):
        w = np.random.normal(0, sd_red, npts)
        r_noise = np.zeros(npts)
        r_noise[0] = w[0]
    
        for i in range(1, npts):
            r_noise[i] = r*r_noise[i-1] + ((1-r**2)**0.5)*w[i]

        return r_noise


class FlareObsDataset(FlareDataset):

    SERIES_SIZE = 300
    
    def __init__(self, timeseries_dir, instrument='Kepler', smooth=False):
        files = []
        for file in os.listdir(timeseries_dir):
            if file.endswith(".csv") or file.endswith(".fits") or file.endswith(".sav"):
                files.append(os.path.join(timeseries_dir, file))
        self.files = files
        self.instrument = instrument
        self.smooth = smooth

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        flare = self.read_flare(idx)
        return flare, 0
        
    def read_flare(self, id_flare):
        path = self.files[id_flare]
        flare = self.read_flare_by_path(path)

        if self.smooth:
            flare = np.convolve(flare, np.ones(5)/5, mode='same')[1:-1]

        if len(flare) != self.SERIES_SIZE:
            flare = self.resample(flare)

        flare = (flare - flare.mean()) / flare.std()  
  
        output = np.array([flare])
        
        return torch.reshape(torch.from_numpy(output).to(torch.float32), (1,len(flare)))

    def read_flare_by_path(self, path):
        if self.instrument == 'Kepler':
            return pd.read_csv(path)['flux'].values
        if self.instrument == 'TESS':
            if path.endswith(".sav"):
                data = readsav(path)
                return np.float32(data['xx'])
            else:
                return ascii.read(path)['col1'].data
        if self.instrument == 'GOES':
            if path.endswith(".fits"):
                return np.array(list(zip(*fits.open(path)[1].data))[1])
            else:
                return ascii.read(path)['col2'].data

    def resample(self, flare):
        y = pd.Series(flare)
        y = y.interpolate()
        y = y.bfill()

        x = np.arange(len(y))
        spl = CubicSpline(x, y.values)

        x_new = np.linspace(x[0], x[-1], self.SERIES_SIZE)
        y_new = spl(x_new)
        
        return y_new
