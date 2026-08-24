import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    """
    Encoder: Extracts spatial feature representations from images using a pre-trained ResNet-50.
    """
    def __init__(self, embed_dim=256):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        # Freeze ResNet feature extractor backbone
        for param in resnet.parameters():
            param.requires_grad = False
            
        # Extract features prior to avgpool/fc layers: Output shape (batch, 2048, 7, 7)
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        
    def forward(self, images):
        features = self.resnet(images)  # (batch_size, 2048, 7, 7)
        features = features.permute(0, 2, 3, 1)  # (batch_size, 7, 7, 2048)
        features = features.view(features.size(0), -1, features.size(-1))  # (batch_size, 49, 2048)
        return features


class BahdanauAttention(nn.Module):
    """
    Bahdanau (Additive) Attention Mechanism: Focuses on specific spatial image regions.
    """
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(BahdanauAttention, self).__init__()
        self.W_encoder = nn.Linear(encoder_dim, attention_dim)
        self.W_decoder = nn.Linear(decoder_dim, attention_dim)
        self.V = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        # encoder_out: (batch_size, 49, 2048)
        # decoder_hidden: (batch_size, decoder_dim)
        att1 = self.W_encoder(encoder_out)  # (batch_size, 49, attention_dim)
        att2 = self.W_decoder(decoder_hidden).unsqueeze(1)  # (batch_size, 1, attention_dim)
        
        # Compute attention scores over 49 spatial locations
        score = self.V(self.relu(att1 + att2)).squeeze(2)  # (batch_size, 49)
        alpha = self.softmax(score)  # (batch_size, 49)
        
        # Context vector via weighted sum over image regions
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (batch_size, 2048)
        return context, alpha


class DecoderRNN(nn.Module):
    """
    Decoder: Autoregressively generates captions word-by-word using LSTM + Attention.
    """
    def __init__(self, embed_dim, decoder_dim, vocab_size, encoder_dim=2048, attention_dim=256):
        super(DecoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Linear layers to transform mean spatial features into initial hidden/cell states
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        
        # Recurrent cell accepting concatenated embedding + context vector
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def forward(self, encoder_out, captions):
        batch_size = encoder_out.size(0)
        seq_len = captions.size(1)
        
        # Initialize LSTM states using average image features
        mean_features = encoder_out.mean(dim=1)
        h = torch.tanh(self.init_h(mean_features))
        c = torch.tanh(self.init_c(mean_features))
        
        embeddings = self.embedding(captions)
        outputs = torch.zeros(batch_size, seq_len, self.vocab_size).to(encoder_out.device)
        
        # Step through text sequence time steps
        for t in range(seq_len):
            context, _ = self.attention(encoder_out, h)
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))
            output = self.fc(h)
            outputs[:, t, :] = output
            
        return outputs