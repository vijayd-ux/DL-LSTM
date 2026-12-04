# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset


## DESIGN STEPS
### STEP 1: 

Start the program and load the NER dataset from the CSV file.

### STEP 2: 

Extract unique words and tags, encode them into numerical values, and group words into sentences.

### STEP 3: 

Pad the sequences to a fixed length and split the dataset into training and testing sets.

### STEP 4: 

Define a Bidirectional LSTM model with an embedding layer and a fully connected output layer.

### STEP 5: 

Train the model using Adam optimizer and Cross Entropy Loss, and evaluate its performance.

### STEP 6: 

1. Plot training and validation loss and predict the named entity tags for sample sentences.


## PROGRAM

### Name: VIJAY D

### Register Number: 212225230300


```python
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torch.nn.utils.rnn import pad_sequence
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# Load and prepare data
data = pd.read_csv("ner_dataset.csv", encoding="latin1").ffill()
words = list(data["Word"].unique())
tags = list(data["Tag"].unique())

if "ENDPAD" not in words:
    words.append("ENDPAD")

word2idx = {w: i + 1 for i, w in enumerate(words)}
tag2idx = {t: i for i, t in enumerate(tags)}
idx2tag = {i: t for t, i in tag2idx.items()}
data.head(50)
print("Unique words in corpus:", data['Word'].nunique())
print("Unique tags in corpus:", data['Tag'].nunique())
print("Unique tags are:", tags)
# Group words by sentences
class SentenceGetter:
    def __init__(self, data):
        self.grouped = data.groupby("Sentence #", group_keys=False).apply(
            lambda s: [(w, t) for w, t in zip(s["Word"], s["Tag"])]
        )
        self.sentences = list(self.grouped)

getter = SentenceGetter(data)
sentences = getter.sentences
sentences[35]
# Encode sentences
X = [[word2idx[w] for w, t in s] for s in sentences]
y = [[tag2idx[t] for w, t in s] for s in sentences]
word2idx
plt.hist([len(s) for s in sentences], bins=50)
plt.show()
# Pad sequences
max_len = 50
X_pad = pad_sequence([torch.tensor(seq) for seq in X], batch_first=True, padding_value=word2idx["ENDPAD"])
y_pad = pad_sequence([torch.tensor(seq) for seq in y], batch_first=True, padding_value=tag2idx["O"])
X_pad = X_pad[:, :max_len]
y_pad = y_pad[:, :max_len]
X_pad[0]
y_pad[0]
# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_pad, y_pad, test_size=0.2, random_state=1)
# Model definition
class BiLSTMTagger(nn.Module):
    

# Model definition


    def __init__(self, vocab_size, tagset_size,
                 embedding_dim=64, hidden_dim=64):

        super(BiLSTMTagger, self).__init__()

        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=word2idx["ENDPAD"]
        )

        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)

    def forward(self, input_ids):

        # Convert word indices into embeddings
        embedded = self.embedding(input_ids)

        # Pass embeddings through BiLSTM
        lstm_out, _ = self.lstm(embedded)

        # Generate tag predictions
        outputs = self.fc(lstm_out)

        return outputs


# Initialize model
model = BiLSTMTagger(
    vocab_size=len(word2idx) + 1,
    tagset_size=len(tag2idx)
).to(device)


# Loss function
loss_fn = nn.CrossEntropyLoss()


# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print(model)
# Training and Evaluation Functions
def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
    # Include the training and evaluation functions

# Training and Evaluation Functions

    train_losses = []
    val_losses = []

    for epoch in range(epochs):

        # Training
        model.train()
        total_train_loss = 0

        for batch in train_loader:

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            # Forward propagation
            outputs = model(input_ids)

            # Ignore padded words during loss calculation
            mask = input_ids != word2idx["ENDPAD"]

            loss = loss_fn(
                outputs[mask],
                labels[mask]
            )

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0

        with torch.no_grad():

            for batch in test_loader:

                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids)

                mask = input_ids != word2idx["ENDPAD"]

                loss = loss_fn(
                    outputs[mask],
                    labels[mask]
                )

                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Training Loss: {avg_train_loss:.4f} "
            f"Validation Loss: {avg_val_loss:.4f}"
        )

    return train_losses, val_losses
def evaluate_model(model, test_loader, X_test, y_test):
    model.eval()
    true_tags, pred_tags = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids)
            preds = torch.argmax(outputs, dim=-1)
            for i in range(len(labels)):
                for j in range(len(labels[i])):
                    if labels[i][j] != tag2idx["O"]:
                        true_tags.append(idx2tag[labels[i][j].item()])
                        pred_tags.append(idx2tag[preds[i][j].item()])
# Run training and evaluation
train_losses, val_losses = train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3)
evaluate_model(model, test_loader, X_test, y_test)
# Plot loss
print('Name: VIJAY D ')
print('Register Number: 212225230300 ')
history_df = pd.DataFrame({"loss": train_losses, "val_loss": val_losses})
history_df.plot(title="Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
# Inference and prediction
i = 125
model.eval()
sample = X_test[i].unsqueeze(0).to(device)
output = model(sample)
preds = torch.argmax(output, dim=-1).squeeze().cpu().numpy()
true = y_test[i].numpy()

print('Name: VIJAY D')
print('Register Number:212225230300     ')
print("{:<15} {:<10} {}\n{}".format("Word", "True", "Pred", "-" * 40))
for w_id, true_tag, pred_tag in zip(X_test[i], y_test[i], preds):
    if w_id.item() != word2idx["ENDPAD"]:
        word = words[w_id.item() - 1]
        true_label = tags[true_tag.item()]
        pred_label = tags[pred_tag]
        print(f"{word:<15} {true_label:<10} {pred_label}")
```

### OUTPUT

## Loss Vs Epoch Plot

<img width="567" height="455" alt="WhatsApp Image 2026-12-04 at 10 20 03 AM" src="https://github.com/user-attachments/assets/1a6c60d9-64ef-44dd-b3eb-3459a513fd14" />


### Sample Text Prediction

Name: VIJAY D              
Register Number: 212225230300  
Word            True       Pred
----------------------------------------
A               O          O
total           O          O
of              O          O
25              O          O
were            O          O
tried           O          O
in              O          O
absentia        O          O
,               O          O
while           O          O
14              O          O
others          O          O
have            O          O
died            O          O
since           O          O
the             O          O
trial           O          O
began           O          O
in              O          O
1994            B-tim      O
.               O          O

## RESULT
Thus, Named Entity Recognition was successfully performed using a Bidirectional LSTM model to identify and classify named entities in sentences.
