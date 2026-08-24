import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

class FlickrDataset(Dataset):
    def __init__(self, root_dir, captions_file, vocab, transform=None, max_samples=1500):
        self.root_dir = root_dir
        self.vocab = vocab
        self.transform = transform
        
        self.image_ids = []
        self.captions = []
        
        with open(captions_file, "r", encoding="utf-8") as f:
            next(f)  # Skip header
            for line in f:
                if len(self.captions) >= max_samples:
                    break  # Stop loading once max_samples limit is reached
                    
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    img_id = parts[0]
                    caption_text = ",".join(parts[1:])
                    img_path = os.path.join(self.root_dir, img_id)
                    
                    if os.path.exists(img_path):
                        self.image_ids.append(img_id)
                        self.captions.append(caption_text)

        print(f"Dataset initialized with {len(self.captions)} valid samples (Capped for fast CPU training).")

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_id = self.image_ids[index]
        img_path = os.path.join(self.root_dir, img_id)
        
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        numericalized_caption = [self.vocab.stoi["<START>"]]
        numericalized_caption.extend(self.vocab.numericalize(caption))
        numericalized_caption.append(self.vocab.stoi["<END>"])

        return image, torch.tensor(numericalized_caption)


class CollateFn:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0].unsqueeze(0) for item in batch]
        imgs = torch.cat(imgs, dim=0)
        targets = [item[1] for item in batch]
        targets = pad_sequence(targets, batch_first=True, padding_value=self.pad_idx)
        return imgs, targets