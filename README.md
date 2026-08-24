# AI Image Caption Generator (PyTorch + Streamlit)

An end-to-end multimodal deep learning pipeline that generates natural language captions for input images. Built from scratch using PyTorch, this project pairs a pre-trained CNN vision encoder with an LSTM sequence decoder enhanced by Bahdanau Additive Attention.

---

## **Architecture Overview**

```text
[Input Image] 
      │
      ▼
[ResNet-50 Encoder] ──► (Spatial Feature Maps) 
                              │
                              ▼
                   [Bahdanau Attention] ◄── [LSTM Hidden State]
                              │
                              ▼
                     [LSTM Decoder Cell] ──► [Generated Word Tokens]
```

* **Encoder:** Pre-trained **ResNet-50** with the classification layer removed, extracting dynamic spatial feature maps ($7 \times 7 \times 2048$) from input images.
* **Attention Mechanism:** **Bahdanau (Additive) Attention** dynamically computes context vectors across spatial image regions at each sequence generation step.
* **Decoder:** **LSTM Network** that generates captions word-by-word based on hidden states, previous word tokens, and attention context.
* **Deployment:** Interactive web interface powered by **Streamlit**.

---

## **Project Structure**

```text
image-caption-generator/
├── src/
│   ├── dataset.py      # Custom PyTorch Dataset & Data Loader with dynamic padding
│   ├── model.py        # ResNet-50 Encoder, Bahdanau Attention, & LSTM Decoder
│   ├── vocab.py        # Vocabulary building and numericalization
│   └── inference.py    # Caption generation pipeline for test images
├── data/               # Local dataset storage (ignored by git)
├── models/             # Saved model checkpoints (.pth, .pkl)
├── app.py              # Interactive Streamlit Web UI
├── train.py            # Model training loop & validation
└── requirements.txt    # Project dependencies
```

---

## **Getting Started**

### **1. Clone & Set Up Environment**
```bash
git clone https://github.com/YOUR_USERNAME/image-caption-generator.git
cd image-caption-generator

python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### **2. Prepare Dataset**
1. Download the **Flickr8k** dataset.
2. Place images inside `data/Images/` and annotations inside `data/captions.txt`.

### **3. Train the Model**
```bash
python train.py
```

### **4. Launch Web Interface**
```bash
streamlit run app.py
```

---

## **Model Limitations & Dataset Bias**

While the custom architecture demonstrates end-to-end multimodal execution, evaluation on test images reveals key domain limitations:

* **Flickr8k Class Imbalance:** The Flickr8k dataset is heavily skewed toward outdoor activities, human sports, and dogs. Categories like cats, vehicles, or indoor scenes are significantly underrepresented.
* **Default Token Predisposition:** Due to class imbalance and CPU-constrained downsampling during training, the LSTM decoder can default to high-frequency token sequences (e.g., predicting *"a dog running"* for unseen animal classes like cats).
* **Mitigation Strategies:** Addressing these failure modes requires scaling training to broader datasets like **MS-COCO**, applying weighted cross-entropy loss to penalize frequent class predictions, and utilizing spatial data augmentations.

---

## **Tech Stack**

* **Frameworks:** Python, PyTorch, Torchvision
* **Frontend:** Streamlit
* **Data Processing:** NLTK, Pandas, Pillow, NumPy
