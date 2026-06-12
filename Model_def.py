import torch
import torch.nn as nn
from torchvision import models


class MultiModalHbNet(nn.Module):
    def __init__(self, n_tabular):
        super().__init__()
        # weights=None: we load the trained weights from the checkpoint,
        # so there is no need to download ImageNet weights at inference time.
        backbone = models.efficientnet_b0(weights=None)
        self.img_feat_dim = backbone.classifier[1].in_features   # 1280 for B0
        backbone.classifier = nn.Identity()
        self.image_branch = backbone

        self.tabular_branch = nn.Sequential(
            nn.Linear(n_tabular, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32),        nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.img_feat_dim + 32, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, image, tabular):
        img_f = self.image_branch(image)
        tab_f = self.tabular_branch(tabular)
        return self.head(torch.cat([img_f, tab_f], dim=1)).squeeze(1)