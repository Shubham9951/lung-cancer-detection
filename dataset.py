import torch
from torch.utils.data import Dataset
from preprocess import process_scan
import os

class LungDataset(Dataset):
    def __init__(self, data_dir, labels):
        self.data_dir = data_dir
        self.labels = labels
        self.scan_ids = list(labels.keys())

    def __len__(self):
        return len(self.scan_ids)

    def __getitem__(self, idx):
        scan_id = self.scan_ids[idx]
        path = os.path.join(self.data_dir, scan_id)
        print("Loading path:", path)
        volume = process_scan(path)
        volume = torch.tensor(volume).unsqueeze(0).float()
        label = torch.tensor(self.labels[scan_id]).float()
        return volume, label