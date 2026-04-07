import torch
import torch.nn as nn
from torchvision import models


class MushroomMultiModal(nn.Module):
    def __init__(self, num_classes=210,
                 habitat_size=31, substrate_size=23, meta_substrate_size=10,
                 embed_dim=16, meta_hidden=64):
        super().__init__()

        # --- Image branch: ViT-B/16 pretrained ---
        vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        vit.heads = nn.Identity()
        self.image_branch = vit

        # --- Metadata branch ---
        self.habitat_embed = nn.Embedding(habitat_size, embed_dim)
        self.substrate_embed = nn.Embedding(substrate_size, embed_dim)
        self.meta_substrate_embed = nn.Embedding(meta_substrate_size, embed_dim)

        meta_input_dim = 3 * embed_dim + 1

        self.metadata_branch = nn.Sequential(
            nn.Linear(meta_input_dim, meta_hidden),
            nn.ReLU(),
            nn.Linear(meta_hidden, meta_hidden),
            nn.ReLU(),
        )

        # --- Fusion layers ---
        self.classifier = nn.Sequential(
            nn.Linear(768 + meta_hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, image, metadata=None):
        img_feat = self.image_branch(image)

        if metadata is not None:
            h = self.habitat_embed(metadata['habitat'])
            s = self.substrate_embed(metadata['substrate'])
            ms = self.meta_substrate_embed(metadata['metaSubstrate'])

            month = metadata['month'].unsqueeze(1)

            meta_feat = torch.cat([h, s, ms, month], dim=1)
            meta_feat = self.metadata_branch(meta_feat)
        else:
            # Image-only mode: zero out metadata features
            meta_feat = torch.zeros(img_feat.size(0), 64, device=img_feat.device)

        fused = torch.cat([img_feat, meta_feat], dim=1)
        out = self.classifier(fused)

        return out
