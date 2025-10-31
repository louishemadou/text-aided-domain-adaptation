import torch
from torch.utils.data import Dataset
import os
import numpy as np

class FeatureDataset(Dataset):
    """
    Dataset containing the CLIP features of the images of one domain of a specific dataset. 
    """
    def __init__(self, clip_model, pretrained, dataset, domain, split):
        """
        Args:
            clip_model (str): The CLIP model name.
            pretrained (str): The pretrained weights to use.
            dataset (str): Name of the dataset.
            domain (str): Domain within the dataset.
            split (str): Split of the dataset, e.g., "train", "test", or "train+test".
        """
        
        root = f"./features/{clip_model}_{pretrained}/image/{dataset}/{domain}"
        if split == "train+test":
            
            features_train = torch.load(os.path.join(root, "train_features.pt")).cpu().float()
            labels_train = torch.load(os.path.join(root, "train_labels.pt"))
            features_test = torch.load(os.path.join(root, "test_features.pt")).cpu().float()
            labels_test = torch.load(os.path.join(root, "test_labels.pt"))

            self.features = torch.vstack([features_train, features_test])
            self.labels = torch.cat([labels_train, labels_test])

        else:
            self.features = torch.load(os.path.join(root, f"{split}_features.pt")).cpu().float()
            self.labels = torch.load(os.path.join(root, f"{split}_labels.pt"))
    
    def __len__(self):
        return self.features.size(0)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

    @torch.no_grad()
    def adapt(self, functions, device, inplace=True):
        """
        Apply a list of functions to the features of the dataset.
        Args:
            functions (list): List of functions to apply to the features.
            device (torch.device): Device to move the features and labels to.
            inplace (bool): If True, modifies the dataset in place. If False, appends the adapted data.
        """
        adapted_features = []
        adapted_labels = []
        for i, function in enumerate(functions):
            adapted_features.append(function(self.features.to(device)).cpu())
            adapted_labels.append(self.labels)
        augmented_features = torch.vstack(adapted_features)
        augmented_labels = torch.cat(adapted_labels)
        if inplace:
            self.features = augmented_features
            self.labels = augmented_labels
        else:
            self.features = torch.vstack([self.features, augmented_features])
            self.labels = torch.cat([augmented_labels, self.labels])
        self.features = self.features.to("cpu")
        self.labels = self.labels.to("cpu")
    

class ConcatDataset(torch.utils.data.Dataset):
    """
    A dataset that concatenates multiple datasets and allows sampling from them with specified probabilities.
    """
    def __init__(self, dataset_list, equalize=True):
        self.datasets = dataset_list
        total_imgs = sum(len(dataset) for dataset in self.datasets)
        if equalize:
            self.probs = [1/len(self.datasets)] * len(self.datasets)
        else:
            self.probs = [len(dataset) / total_imgs for dataset in self.datasets]

    def __getitem__(self, i):
        chosen_dataset = self.datasets[np.random.choice(len(self.datasets), 1, p=np.array(self.probs))[0]]
        i = i % len(chosen_dataset)
        return chosen_dataset[i]

    def __len__(self):
        return  max(len(d) for d in self.datasets)

class _InfiniteSampler(torch.utils.data.Sampler):
    """
    Wraps another Sampler to yield an infinite stream.
    """
    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            for batch in self.sampler:
                yield batch

class InfiniteDataLoader:
    """
    A DataLoader that provides an infinite iterator over a dataset, optionally weighted.
    """
    def __init__(self, dataset, weights, batch_size, num_workers):
        super().__init__()

        if weights is not None:
            sampler = torch.utils.data.WeightedRandomSampler(weights,
                replacement=True,
                num_samples=batch_size)
        else:
            sampler = torch.utils.data.RandomSampler(dataset,
                replacement=True)

        if weights == None:
            weights = torch.ones(len(dataset))

        batch_sampler = torch.utils.data.BatchSampler(
            sampler,
            batch_size=batch_size,
            drop_last=True)

        self._infinite_iterator = iter(torch.utils.data.DataLoader(
            dataset,
            num_workers=num_workers,
            batch_sampler=_InfiniteSampler(batch_sampler)
        ))

    def __iter__(self):
        while True:
            yield next(self._infinite_iterator)

    def __len__(self):
        raise ValueError