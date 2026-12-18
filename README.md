# 🧠 Learn about GRUs

Hands-on notebook exploring **Gated Recurrent Units (GRUs)** and how they stack up against a vanilla **SimpleRNN** and an **LSTM** on a real NLP task: IMDB movie-review sentiment classification, built with TensorFlow / Keras.

---

## 📌 What this project covers

- Why plain RNNs struggle with long sequences (vanishing gradients)
- How **LSTM** and **GRU** use gates to remember what matters
- Building, training and evaluating all three models under identical settings
- Comparing accuracy, loss and training time side by side

## 🗂️ Repository structure

```
Learn_about_GRUs/
├── GRUs.ipynb    # Full walkthrough: data prep → RNN → LSTM → GRU → evaluation
└── README.md
```

## 📊 Dataset

**IMDB Movie Reviews** (built into Keras): 50,000 reviews labelled positive or negative.

| Setting | Value |
|---|---|
| Vocabulary size | 10,000 most frequent words |
| Sequence length | 200 tokens (post-padded) |
| Training samples | 25,000 |
| Test samples | 25,000 |

## 🏗️ Model architecture

All three models share the same structure. Only the recurrent layer changes:

```
Embedding(10000, 128) → [SimpleRNN | LSTM | GRU](128) → Dense(1, sigmoid)
```

- **Optimizer:** Adam
- **Loss:** Binary cross-entropy
- **Training:** 5 epochs, batch size 32, 20% validation split

## 📈 Results

| Model | Final Train Acc | Final Val Acc | Test Accuracy | Test Loss |
|---|---|---|---|---|
| SimpleRNN | 62.7% | 57.7% | 56.6% | 0.6824 |
| LSTM | 95.3% | 87.8% | 86.3% | 0.3604 |
| **GRU** | **98.0%** | 87.4% | **86.6%** | 0.4309 |

### 🔍 Key takeaways

- The **SimpleRNN barely learns** on 200-token reviews, staying only slightly above chance.
- **LSTM and GRU both jump to ~86–87%** test accuracy, showing how much gating helps.
- **GRU edges out LSTM on test accuracy** with a simpler design (2 gates vs. 3), though it overfits a bit more (train 98% vs. val 87%).
- Adding dropout or early stopping would be a natural next step.

## ⚙️ Getting started

**1. Clone the repo**
```bash
git clone https://github.com/FaijAhamed-ML/Learn_about_GRUs.git
cd Learn_about_GRUs
```

**2. Install dependencies**
```bash
pip install tensorflow numpy jupyter
```

**3. Run the notebook**
```bash
jupyter notebook GRUs.ipynb
```

## 🧰 Tech stack

Python · TensorFlow · Keras · NumPy · Jupyter Notebook

## 🚀 Possible next steps

- Bidirectional GRU
- Stacked GRU layers
- Dropout / recurrent dropout to reduce overfitting
- Pretrained word embeddings (GloVe)

## 👤 Author

**Faij Ahamed**
GitHub: [FaijAhamed-ML](https://github.com/FaijAhamed-ML)

---

⭐ If you found this helpful, consider starring the repo!
