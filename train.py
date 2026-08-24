import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
import pandas as pd

from src.vocab import Vocabulary
from src.dataset import FlickrDataset, CollateFn
from src.model import EncoderCNN, DecoderRNN

def train():
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    embed_dim = 256
    decoder_dim = 512
    attention_dim = 256
    batch_size = 32
    learning_rate = 3e-4
    num_epochs = 10

    # Paths
    images_dir = "data/Images"
    captions_file = "data/captions.txt"
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    # 1. Build or Load Vocabulary
    print("Building vocabulary...")
    df = pd.read_csv(captions_file)
    captions_list = df["caption"].astype(str).tolist()
    
    vocab = Vocabulary(freq_threshold=5)
    vocab.build_vocabulary(captions_list)
    vocab.save(os.path.join(models_dir, "vocab.pkl"))
    print(f"Vocabulary built! Total vocab size: {len(vocab)}")

    # 2. Image Transformations
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    # 3. Dataset & DataLoader
    dataset = FlickrDataset(
        root_dir=images_dir,
        captions_file=captions_file,
        vocab=vocab,
        transform=transform
    )
    pad_idx = vocab.stoi["<PAD>"]
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=CollateFn(pad_idx=pad_idx),
        num_workers=0
    )

    # 4. Initialize Models
    encoder = EncoderCNN(embed_dim=embed_dim).to(device)
    decoder = DecoderRNN(
        embed_dim=embed_dim,
        decoder_dim=decoder_dim,
        vocab_size=len(vocab),
        attention_dim=attention_dim
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    params = list(decoder.parameters()) + list(encoder.resnet.parameters())
    optimizer = optim.Adam(params, lr=learning_rate)

    # 5. Training Loop
    print("Starting training...")
    for epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        total_loss = 0

        for idx, (images, captions) in enumerate(dataloader):
            images = images.to(device)
            captions = captions.to(device)

            optimizer.zero_grad()
            features = encoder(images)
            
            # Forward pass: strip <END> token from targets input to match sequence length
            outputs = decoder(features, captions[:, :-1])
            
            # Calculate loss against ground truth targets (excluding <START> token)
            targets = captions[:, 1:]
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.reshape(-1))

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if idx % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{idx}/{len(dataloader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] Complete - Average Loss: {avg_loss:.4f}")

        # Save Checkpoints
        torch.save(encoder.state_dict(), os.path.join(models_dir, "encoder.pth"))
        torch.save(decoder.state_dict(), os.path.join(models_dir, "decoder.pth"))

    print("Training finished and checkpoints saved successfully!")

if __name__ == "__main__":
    train()