import torch
from PIL import Image
import torchvision.transforms as T

def generate_caption(image_path, encoder, decoder, vocab, max_length=20, device="cpu"):
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        features = encoder(image_tensor)
        mean_features = features.mean(dim=1)
        
        h = torch.tanh(decoder.init_h(mean_features))
        c = torch.tanh(decoder.init_c(mean_features))

        word_idx = vocab.stoi["<START>"]
        caption = []

        for _ in range(max_length):
            word_tensor = torch.tensor([word_idx]).to(device)
            embeddings = decoder.embedding(word_tensor)
            context, _ = decoder.attention(features, h)
            
            lstm_input = torch.cat([embeddings, context], dim=1)
            h, c = decoder.lstm_cell(lstm_input, (h, c))
            output = decoder.fc(h)
            
            predicted_idx = output.argmax(dim=1).item()
            
            if predicted_idx == vocab.stoi["<END>"]:
                break
                
            caption.append(vocab.itos[predicted_idx])
            word_idx = predicted_idx

    return " ".join(caption)