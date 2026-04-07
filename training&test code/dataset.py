import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CAT_COLS = ['habitat', 'substrate', 'metaSubstrate']
NUM_COLS = ['month']


class MushroomDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, label_encoders=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

        # --- Handle categorical features ---
        for col in CAT_COLS:
            self.df[col] = self.df[col].fillna('unknown').astype(str)

        # Build or reuse label encoders
        if label_encoders is None:
            self.label_encoders = {}
            for col in CAT_COLS:
                unique_vals = sorted(self.df[col].unique())
                self.label_encoders[col] = {v: i for i, v in enumerate(unique_vals)}
            # Species label encoding (210 classes)
            species_vals = sorted(self.df['species'].unique())
            self.label_encoders['species'] = {v: i for i, v in enumerate(species_vals)}
        else:
            self.label_encoders = label_encoders

        # Filter out species not in class_map
        self.df = self.df[self.df['species'].isin(self.label_encoders['species'].keys())].reset_index(drop=True)

        # Filter out rows where image file doesn't exist
        self.df = self.df[self.df['filename'].apply(
            lambda f: os.path.exists(os.path.join(self.img_dir, f))
        )].reset_index(drop=True)

        # Encode categorical columns to integer indices
        for col in CAT_COLS:
            mapping = self.label_encoders[col]
            fallback = len(mapping)
            self.df[col + '_idx'] = self.df[col].map(lambda x, m=mapping, f=fallback: m.get(x, f))

        # --- Handle numerical features ---
        self.df['month'] = self.df['month'].fillna(self.df['month'].median())
        self.df['month'] = self.df['month'] / 12.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.img_dir, row['filename'])
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        metadata = {
            'habitat': torch.tensor(row['habitat_idx'], dtype=torch.long),
            'substrate': torch.tensor(row['substrate_idx'], dtype=torch.long),
            'metaSubstrate': torch.tensor(row['metaSubstrate_idx'], dtype=torch.long),
            'month': torch.tensor(row['month'], dtype=torch.float),
        }

        label = self.label_encoders['species'].get(row['species'], -1)

        return image, metadata, label
