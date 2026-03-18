import torch
import torch.nn as nn
import pytorch_lightning as pl

class FeatureExtractor(pl.LightningModule):
    def __init__(self, input_length=296, in_channels=1,
                 layers_sizes=(64, 128, 64), kernel_sizes=(8, 5, 3)):
        super().__init__()
        self.save_hyperparameters()

        size1, size2, size3 = layers_sizes
        k1, k2, k3 = kernel_sizes

        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels, size1, kernel_size=k1, padding="same", bias=False),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Conv1d(size1, size2, kernel_size=k2, padding="same", bias=False),
            nn.ReLU()
        )
        self.layer3 = nn.Sequential(
            nn.Conv1d(size2, size3, kernel_size=k3, padding="same", bias=False),
            nn.ReLU()
        )

        # Global average pooling across time axis → (batch, size3, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)


    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)            # (batch, size3, 1)
        x = torch.flatten(x, 1)     # (batch, size3)
        return x  # feature vector


class DeepSVDDSoftBoundary(pl.LightningModule):
    def __init__(self, input_length, num_channels, feature_dim=64, nu=0.1, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.model = FeatureExtractor(input_length=input_length, in_channels=num_channels)
        self.lr = lr
        self.nu = nu

        # Register c and R for checkpointing
        self.register_buffer("c", torch.zeros(feature_dim))  
        self.R = nn.Parameter(torch.tensor(0.01), requires_grad=False)

    def configure_optimizers(self):
        return torch.optim.Adam(
            list(self.model.parameters()), 
            lr=self.hparams.lr,
            weight_decay=1e-6,
        )

    def training_step(self, batch, batch_idx):
        x, y = batch
        features = self.model(x)

        dist_sq = torch.sum((features - self.c)**2, dim=1)
        loss = self.R**2 + (1/self.nu) * torch.mean(torch.clamp(dist_sq - self.R**2, min=0))
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        # Update R using current distances
        all_dists = []
        self.eval() 
        with torch.no_grad():  # disable grad tracking
            for batch in self.trainer.train_dataloader:
                x, _ = batch
                x = x.to(self.device)
                z = self.model(x)
                dist = torch.sum((z - self.c) ** 2, dim=1)
                all_dists.append(dist)
        all_dists = torch.cat(all_dists)
        self.R.data = torch.quantile(torch.sqrt(all_dists), 1 - self.nu)
        self.train()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        features = self.model(x)

        dist_sq = torch.sum((features - self.c)**2, dim=1)
        loss = self.R**2 + (1/self.nu) * torch.mean(torch.clamp(dist_sq - self.R**2, min=0))
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def predict_step(self, batch, batch_idx):
        x, _ = batch
        features = self.model(x)
        loss = torch.sum((features - self.c)**2, dim=1)
        return loss, features