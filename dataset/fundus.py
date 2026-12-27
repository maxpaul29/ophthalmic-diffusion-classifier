import os
import polars as pl
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from utils.wavelet import wavelet_dec_2

class FundusDataset(Dataset):
    def __init__(self, data_path, split="train", wavelet_transform=False, image_size=(256,256), split_prefix="fundus", csv_path=None):
        """
        Args:
            data_path (str): Path to the Fundus dataset.
            split (str): Dataset split to use. One of "train", "valid", "test".
            wavelet_transform (bool): Whether to apply wavelet transform to the images.
            image_size (tuple): Size to resize the images to.
            split_prefix (str): Which CSV split set to load, i.e. reads
                dataset/splits/{split_prefix}-{split}.csv. Use "fundus" for the
                Kaggle fundus data or "drusen" / "drusen-fold{i}" for the Drusen set
                (the Phase-1 pretraining split "pretrain-mogon" is on the
                drusen-mogon branch).
            csv_path (str): Optional: read this image list (columns image_name,target)
                instead of the split CSV.

        Note:
            Everything is derived from the train split.
        """
        self.wavelet_transform = wavelet_transform
        self.data_path = data_path
        self.split = split if split != "test" else "valid"
        self.image_size = image_size

        # Get images path
        self.img_dir = os.path.join(self.data_path, "train")

        # Load the requested split CSV (split_prefix selects which experiment's splits)
        if csv_path is not None:
            self.data = pl.read_csv(csv_path)
        elif split in ("train", "valid", "test"):
            self.data = pl.read_csv(f"dataset/splits/{split_prefix}-{split}.csv")
        else:
            raise ValueError(f"Unknown split '{split}', expected one of train/valid/test")

        # Print length of dataset
        print(f"Dataset length: {len(self.data)}")

        # Print label column name
        print(f"Label column name: {self.data.columns[1]}")
        
        # Get unique label and their counts from the polars dataframe
        print(self.data.group_by("target").count().sort("target"))

    def transforms(self):
        return transforms.Compose([
            transforms.Resize((self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5)
    ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Get row data
        row = self.data[idx]
        rel_path = f'{row["image_name"].item()}'
        img_path = os.path.join(self.data_path, rel_path)
        label = int(row["target"].item())

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Convert image to tensor
        image = self.transforms()(image)

        if self.wavelet_transform:
            image = wavelet_dec_2(image) / 2

        return image, label
    
class FundusDataLoader:
    def __init__(self, wavelet_transform, data_path, cf_label=None, batch_size=64, num_workers=4, image_size=(256,256), split_prefix="fundus"):
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cf_label = cf_label

        # Initialize datasets
        self.train_dataset = FundusDataset(data_path=self.data_path, split="train", wavelet_transform=wavelet_transform, image_size=image_size, split_prefix=split_prefix)
        self.val_dataset = FundusDataset(data_path=self.data_path, split="valid", wavelet_transform=wavelet_transform, image_size=image_size, split_prefix=split_prefix)
        self.test_dataset = FundusDataset(data_path=self.data_path, split="test", wavelet_transform=wavelet_transform, image_size=image_size, split_prefix=split_prefix)

        # Initialize DataLoaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    def collate_fn(self, batch):
        # Extract the images and labels from the batch
        images, labels = zip(*batch)

        if self.cf_label is not None:
            # Make all labels the cf_label
            original_labels = labels
            labels = [self.cf_label for _ in labels]

        return {
            "images": torch.stack(images),
            "prompt": torch.tensor(labels),
            "original_labels": torch.tensor(original_labels) if self.cf_label is not None else None,
        }

    def get_train_loader(self):
        return self.train_loader

    def get_val_loader(self):
        return self.val_loader

    def get_test_loader(self):
        return self.test_loader

    def get_eval_loader(self, eval_split=None, eval_csv=None, evaluation_batches=None):
        """
        Loader for inference.py: the test split unless the CONFIG names another split
        (eval_split: "valid") or an own image list (eval_csv: path of a CSV with the
        columns image_name,target). None of these loaders shuffles.
        """
        if eval_csv:
            if eval_split:
                raise ValueError("Set either eval_split or eval_csv, not both")
            dataset = FundusDataset(data_path=self.data_path, split="test", csv_path=eval_csv,
                                    wavelet_transform=self.test_dataset.wavelet_transform,
                                    image_size=self.test_dataset.image_size)
            loader = DataLoader(dataset, batch_size=self.batch_size, collate_fn=self.collate_fn,
                                shuffle=False, num_workers=self.num_workers, pin_memory=True,
                                persistent_workers=True)
        elif eval_split in (None, "", "test"):
            loader = self.test_loader
        elif eval_split == "valid":
            loader = self.val_loader
        else:
            raise ValueError(f"eval_split must be 'test' or 'valid', got {eval_split!r}")
        # evaluate() stops after batch index evaluation_batches; fail now instead of
        # after the whole evaluation if that would cut the image list short.
        if evaluation_batches is not None and len(loader) > evaluation_batches + 1:
            raise ValueError(f"{len(loader)} batches to evaluate, but evaluation_batches={evaluation_batches}")
        return loader
