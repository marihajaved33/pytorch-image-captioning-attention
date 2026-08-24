import os
import torch
import streamlit as st
from PIL import Image

from src.vocab import Vocabulary
from src.model import EncoderCNN, DecoderRNN
from src.inference import generate_caption

# Page Config
st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="🖼️",
    layout="centered"
)

# App Title & Description
st.title("🖼️ AI Image Caption Generator")
st.markdown(
    "Upload an image below, and the **Custom PyTorch CNN-LSTM Model with Bahdanau Attention** "
    "will generate a descriptive natural language caption."
)

@st.cache_resource
def load_model_and_vocab():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = "models"
    
    vocab_path = os.path.join(models_dir, "vocab.pkl")
    encoder_path = os.path.join(models_dir, "encoder.pth")
    decoder_path = os.path.join(models_dir, "decoder.pth")

    if not (os.path.exists(vocab_path) and os.path.exists(encoder_path) and os.path.exists(decoder_path)):
        return None, None, None, None

    # Load Vocab
    vocab = Vocabulary.load(vocab_path)

    # Initialize and Load Encoder
    encoder = EncoderCNN(embed_dim=256).to(device)
    encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    encoder.eval()

    # Initialize and Load Decoder
    decoder = DecoderRNN(
        embed_dim=256,
        decoder_dim=512,
        vocab_size=len(vocab),
        attention_dim=256
    ).to(device)
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    decoder.eval()

    return encoder, decoder, vocab, device

# Load models
encoder, decoder, vocab, device = load_model_and_vocab()

if vocab is None:
    st.warning("⚠️ Model checkpoints not found in `models/`. Please run `python train.py` first to train the model.")
else:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("✨ Generate Caption", type="primary"):
            with st.spinner("Analyzing image features & running attention decoder..."):
                temp_image_path = "temp_uploaded_img.jpg"
                image.save(temp_image_path)

                caption = generate_caption(
                    image_path=temp_image_path,
                    encoder=encoder,
                    decoder=decoder,
                    vocab=vocab,
                    max_length=20,
                    device=device
                )

                if os.path.exists(temp_image_path):
                    os.remove(temp_image_path)

            st.success("### Generated Caption:")
            st.info(f"**\"{caption.capitalize()}\"**")