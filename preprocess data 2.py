import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from scipy.signal import resample
from transformers import DistilBertModel, GPT2LMHeadModel, GPT2Tokenizer
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer

# Step 1: Preprocess EEG Data
def downsample_eeg(eeg, orig_fs=500, target_fs=500):
    """Downsample EEG to target frequency."""
    try:
        num_samples = int(eeg.shape[1] * target_fs / orig_fs)
        return resample(eeg, num_samples, axis=1)
    except Exception as e:
        print(f"Error in downsample_eeg: {e}, EEG shape: {eeg.shape}")
        raise

def preprocess_eeg(eeg, channels=116, target_channels=116, segment_length=2000):
    """Preprocess EEG: select channels, segment, normalize."""
    try:
        if len(eeg.shape) != 2:
            raise ValueError(f"Expected 2D EEG array, got shape: {eeg.shape}")
        if eeg.shape[0] != channels:
            print(f"Warning: Expected {channels} channels, got {eeg.shape[0]}")
            eeg = eeg[:target_channels, :] if eeg.shape[0] > target_channels else np.pad(eeg, ((0, target_channels - eeg.shape[0]), (0, 0)), mode='constant')
        if eeg.shape[1] > segment_length:
            eeg = eeg[:, :segment_length]
        elif eeg.shape[1] < segment_length:
            eeg = np.pad(eeg, ((0, 0), (0, segment_length - eeg.shape[1])), mode='constant')
        eeg = (eeg - np.mean(eeg, axis=1, keepdims=True)) / (np.std(eeg, axis=1, keepdims=True) + 1e-8)
        return eeg
    except Exception as e:
        print(f"Error in preprocess_eeg: {e}, EEG shape: {eeg.shape}")
        raise

def load_and_group_data(pkl_path):
    """Load pickle file and group by sentence_idx."""
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        df = pd.DataFrame(data)
        required_keys = ['word', 'eeg', 'sentence_idx', 'word_idx']
        if not all(key in df.columns for key in required_keys):
            raise ValueError(f"Data missing required keys: {required_keys}")
        df['eeg'] = df['eeg'].apply(lambda x: preprocess_eeg(x, channels=116, target_channels=116, segment_length=2000))
        sentences = df.groupby('sentence_idx')
        sentence_data = [
            {
                'eeg': np.stack(group['eeg'].values),  # Shape: (num_words, channels, time_steps)
                'text': ' '.join(group['word'].tolist())
            }
            for idx, group in sentences
        ]
        print(f"Sample sentence data: {sentence_data[0]['text']}, EEG shape: {sentence_data[0]['eeg'].shape}")
        return sentence_data
    except Exception as e:
        print(f"Error in load_and_group_data: {e}")
        raise

# Step 2: Define CNN Model
class EEGCNN(nn.Module):
    def __init__(self, num_channels=116, output_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(num_channels, 64, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(128 * (2000 // 4), output_dim)

    def forward(self, x):
        try:
            x = self.relu(self.conv1(x))
            x = self.pool(x)
            x = self.relu(self.conv2(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x
        except Exception as e:
            print(f"Error in EEGCNN forward: {e}, Input shape: {x.shape}")
            raise

# Step 3: Define EEG-BERT with Text Generation
class EEGBERTText(nn.Module):
    def __init__(self, cnn_output_dim=128, bert_hidden_dim=768, gpt2_dim=768, max_length=50):
        super().__init__()
        self.cnn = EEGCNN(num_channels=116, output_dim=cnn_output_dim)
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.pool = nn.AdaptiveAvgPool1d(max_length)
        self.fc = nn.Linear(cnn_output_dim, bert_hidden_dim)
        self.gpt2 = GPT2LMHeadModel.from_pretrained('gpt2')
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.dropout = nn.Dropout(0.1)
        self.max_length = max_length

    def forward(self, eeg, text_ids=None):
        try:
            batch_size, num_words = eeg.size(0), eeg.size(1)
            eeg = eeg.view(-1, eeg.size(2), eeg.size(3))
            cnn_features = self.cnn(eeg)
            cnn_features = cnn_features.view(batch_size, num_words, -1)
            bert_inputs = self.fc(cnn_features)
            bert_inputs = self.dropout(bert_inputs)
            bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
            bert_outputs = self.pool(bert_outputs.permute(0, 2, 1)).permute(0, 2, 1)
            if text_ids is not None and bert_outputs.size(1) != text_ids.size(1):
                raise ValueError(f"Sequence length mismatch: bert_outputs {bert_outputs.size(1)} vs text_ids {text_ids.size(1)}")
            gpt2_outputs = self.gpt2(inputs_embeds=bert_outputs, labels=text_ids)
            return gpt2_outputs
        except Exception as e:
            print(f"Error in EEGBERTText forward: {e}, EEG shape: {eeg.shape}, Text_ids shape: {text_ids.shape if text_ids is not None else 'None'}")
            raise

    def generate_text(self, eeg, max_length=50):
        """Generate text from EEG."""
        try:
            with torch.no_grad():
                cnn_features = self.cnn(eeg.view(-1, eeg.size(2), eeg.size(3)))
                cnn_features = cnn_features.view(eeg.size(0), eeg.size(1), -1)
                bert_inputs = self.fc(cnn_features)
                bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
                bert_outputs = self.pool(bert_outputs.permute(0, 2, 1)).permute(0, 2, 1)
                if bert_outputs.size(1) != self.max_length:
                    raise ValueError(f"Expected bert_outputs sequence length {self.max_length}, got {bert_outputs.size(1)}")
                attention_mask = torch.ones(bert_outputs.size(0), bert_outputs.size(1), device=bert_outputs.device)
                print(f"Generating text: EEG shape: {eeg.shape}, Inputs_embeds shape: {bert_outputs.shape}, Attention_mask shape: {attention_mask.shape}")
                generated = self.gpt2.generate(
                    inputs_embeds=bert_outputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_length,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
            return text
        except Exception as e:
            print(f"Error in generate_text: {e}, EEG shape: {eeg.shape}")
            raise

# Step 4: Create Dataset
class EEGTextDataset(Dataset):
    def __init__(self, sentence_data, tokenizer, max_length=50):
        self.data = sentence_data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        try:
            eeg = torch.tensor(self.data[idx]['eeg'], dtype=torch.float32)
            text = self.data[idx]['text']
            text_tokens = self.tokenizer(text, return_tensors='pt', max_length=self.max_length, padding='max_length', truncation=True)
            return eeg, text_tokens['input_ids'].squeeze()
        except Exception as e:
            print(f"Error in EEGTextDataset __getitem__: {e}, Index: {idx}")
            raise

# Custom Collate Function
def eeg_collate_fn(batch):
    """Pad EEG tensors to match max num_words in batch."""
    try:
        eegs, texts = zip(*batch)
        max_words = max(eeg.shape[0] for eeg in eegs)
        padded_eegs = [
            F.pad(eeg, (0, 0, 0, 0, 0, max_words - eeg.shape[0]), mode='constant', value=0)
            for eeg in eegs
        ]
        return torch.stack(padded_eegs), torch.stack(texts)
    except Exception as e:
        print(f"Error in eeg_collate_fn: {e}")
        raise

# Step 5: Training Function
def train_model(sentence_data, epochs=20, batch_size=8, lr=2e-5, max_length=50, patience=5):
    """Fine-tune EEG-BERT model with early stopping."""
    try:
        # Split data into train and validation (80-20 split)
        train_size = int(0.8 * len(sentence_data))
        train_data = sentence_data[:train_size]
        val_data = sentence_data[train_size:]
        
        # Initialize model
        model = EEGBERTText(max_length=max_length)
        tokenizer = model.tokenizer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Create dataloaders
        train_dataset = EEGTextDataset(train_data, tokenizer, max_length=max_length)
        val_dataset = EEGTextDataset(val_data, tokenizer, max_length=max_length)
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=eeg_collate_fn)
        val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=eeg_collate_fn)
        
        # Optimizer
        optimizer = AdamW(model.parameters(), lr=lr)
        
        # Early stopping variables
        best_val_loss = float('inf')
        epochs_no_improve = 0
        best_model_path = 'eeg_bert_best.pt'
        
        # Training loop
        model.train()
        for epoch in range(epochs):
            total_train_loss = 0
            for eeg, text_ids in tqdm(train_dataloader, desc=f"Epoch {epoch+1}"):
                eeg, text_ids = eeg.to(device), text_ids.to(device)
                optimizer.zero_grad()
                outputs = model(eeg, text_ids)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()
            
            avg_train_loss = total_train_loss / len(train_dataloader)
            print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}")
            
            # Validation
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for eeg, text_ids in val_dataloader:
                    eeg, text_ids = eeg.to(device), text_ids.to(device)
                    outputs = model(eeg, text_ids)
                    total_val_loss += outputs.loss.item()
            
            avg_val_loss = total_val_loss / len(val_dataloader)
            print(f"Epoch {epoch+1}, Validation Loss: {avg_val_loss:.4f}")
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            
            model.train()
        
        # Load best model
        model.load_state_dict(torch.load(best_model_path, weights_only=True))
        return model
    except Exception as e:
        print(f"Error in train_model: {e}")
        raise

# Step 6: Evaluation Function
def evaluate_model(sentence_data, model_path='eeg_bert_best.pt', batch_size=8, max_length=50):
    """Evaluate fine-tuned model."""
    try:
        model = EEGBERTText(max_length=max_length)
        model.load_state_dict(torch.load(model_path, weights_only=True))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()
        
        dataset = EEGTextDataset(sentence_data, model.tokenizer, max_length=max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=eeg_collate_fn)
        
        bleu_scores = []
        rouge_scores = []
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        for eeg, text_ids in dataloader:
            eeg = eeg.to(device)
            true_text = model.tokenizer.batch_decode(text_ids, skip_special_tokens=True)
            pred_text = [model.generate_text(eeg[i:i+1], max_length=max_length) for i in range(eeg.size(0))]
            
            for true, pred in zip(true_text, pred_text):
                print(f"Reference: {true}")
                print(f"Generated: {pred}")
                bleu = sentence_bleu([true.split()], pred.split())
                rouge = scorer.score(true, pred)
                bleu_scores.append(bleu)
                rouge_scores.append(rouge)
        
        avg_bleu = sum(bleu_scores) / len(bleu_scores)
        avg_rouge1 = sum(r['rouge1'].fmeasure for r in rouge_scores) / len(rouge_scores)
        avg_rougeL = sum(r['rougeL'].fmeasure for r in rouge_scores) / len(rouge_scores)
        
        print(f"Average BLEU: {avg_bleu:.4f}")
        print(f"Average ROUGE-1: {avg_rouge1:.4f}")
        print(f"Average ROUGE-L: {avg_rougeL:.4f}")
    except Exception as e:
        print(f"Error in evaluate_model: {e}")
        raise

# Main Execution
if __name__ == "__main__":
    pkl_path = r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\cnn_short.pkl"
    epochs = 20
    batch_size = 8
    lr = 2e-5
    max_length = 50
    patience = 5
    
    print("Loading and preprocessing data...")
    sentence_data = load_and_group_data(pkl_path)
    print(f"Processed {len(sentence_data)} sentences")
    
    print("Starting training...")
    model = train_model(sentence_data, epochs=epochs, batch_size=batch_size, lr=lr, max_length=max_length, patience=patience)
    
    print("Evaluating model...")
    evaluate_model(sentence_data, max_length=max_length)