import torch
from torch.utils.data import Dataset

#Define dataclass for the dataset
class CustomDataset(Dataset):
    def __init__(self, data, color, device='cpu'):
        if not isinstance(data, torch.Tensor):
            self.data = torch.from_numpy(data).float().to(device)
        else:
            self.data = data.to(device)
        self.color = color

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.color[idx], idx