import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from scipy.signal import resample
from transformers import BertModel, GPT2LMHeadModel, GPT2Tokenizer
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer

def load_and_group_data(pkl_path = r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_med_samples_10.pkl"):
    """Load pickle file, and group by sentence_idx."""
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        df = pd.DataFrame(data)
        required_keys = ['word', 'eeg', 'sentence_idx', 'word_idx']
        if not all(key in df.columns for key in required_keys):
            raise ValueError(f"Data missing required keys: {required_keys}")

        df['eeg'] = df['eeg'].apply(lambda x: x.T)
        # Group by sentence_idx
        sentences = df.groupby('sentence_idx')
        sentence_data = [
            {
                'eeg': np.stack(group['eeg'].values),  # Shape: (num_words, 105, median_len)
                'text': ' '.join(group['word'].tolist())
            }
            for idx, group in sentences
        ]
        # for sentence in sentence_data:
        #     print(f"Formed sentence: {sentence['text']}")

        print(f"Sample sentence: {sentence_data[0]['text']}, EEG shape: {sentence_data[0]['eeg'].shape}")
        return sentence_data

    except Exception as e:
        print(f"Error in load_and_group_data: {e}")
        raise

# Step 2: Define CNN Model
class EEGCNN(nn.Module):
    def __init__(self, num_channels=105, output_dim=256):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=num_channels, out_channels=64, kernel_size=5)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, dilation=2, padding=4)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        
        # Placeholder for fc; we’ll set it later once we know the actual size
        self.fc = None

    def forward(self, x):
        try:
            x = self.relu(self.conv1(x))   # (B, 64, T1)
            x = self.pool(x)               # (B, 64, T1//2)
            x = self.relu(self.conv2(x))   # (B, 128, T2)
            x = self.pool(x)               # (B, 128, T2//2)
            x = self.relu(self.conv3(x))
            x = self.pool(x)
            x = self.relu(self.conv4(x))
            x = self.pool(x)

            x = x.view(x.size(0), -1)      # Flatten

            # Set fc dynamically on first pass
            if self.fc is None:
                self.fc = nn.Linear(x.size(1), 128)
                self.fc.to(x.device)  # Move to correct device

            x = self.fc(x)
            return x
        except Exception as e:
            print(f"Error in EEGCNN forward: {e}, Input shape: {x.shape}")
            raise


# Step 3: Define EEG-BERT with Text Generation
class EEGBERTText(nn.Module):
    def __init__(self, cnn_output_dim=256, bert_hidden_dim=768, gpt2_dim=768, max_length=50):
        super().__init__()
        self.cnn = EEGCNN(num_channels=105, output_dim=cnn_output_dim)
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.bert = None
        self.pool = nn.AdaptiveAvgPool1d(max_length)  # Match text max_length
        self.fc = nn.Linear(cnn_output_dim, bert_hidden_dim)
        self.gpt2 = GPT2LMHeadModel.from_pretrained('gpt2')
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.dropout = nn.Dropout(0.1)  # Prevent overfitting
        self.max_length = max_length

    def forward(self, eeg, text_ids=None):
        try:
            # eeg: (batch, num_words, channels, time_steps)
            batch_size, num_words = eeg.size(0), eeg.size(1)
            
            # Process each word's EEG through CNN
            eeg = eeg.view(-1, eeg.size(2), eeg.size(3))  # (batch * num_words, channels, time_steps)
            print("eeeeeeeeeeg", eeg.shape)

            cnn_features = self.cnn(eeg)  # (batch * num_words, cnn_output_dim)
            cnn_features = cnn_features.view(batch_size, num_words, -1)  # (batch, num_words, cnn_output_dim)
            
            # Map to BERT input dimension
            bert_inputs = self.fc(cnn_features)  # (batch, num_words, bert_hidden_dim)
            bert_inputs = self.dropout(bert_inputs)
            
            # # Feed to BERT
            # bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state  # (batch, num_words, bert_hidden_dim)
            # # Pool to fixed size (match text max_length)
            # bert_outputs = self.pool(bert_outputs.permute(0, 2, 1)).permute(0, 2, 1)  # (batch, max_length, bert_hidden_dim)
            # Just pool EEG-based embeddings
            gpt2_inputs = self.pool(bert_inputs.permute(0, 2, 1)).permute(0, 2, 1)

            # Validate shapes
            if text_ids is not None and gpt2_inputs.size(1) != text_ids.size(1):
                raise ValueError(f"Sequence length mismatch: bert_outputs {gpt2_inputs.size(1)} vs text_ids {text_ids.size(1)}")
            
            # Feed to GPT-2
            #gpt2_outputs = self.gpt2(inputs_embeds=bert_outputs, labels=text_ids)
            gpt2_outputs = self.gpt2(inputs_embeds=gpt2_inputs, labels=text_ids)

            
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
                #bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
                bert_outputs = self.pool(bert_inputs.permute(0, 2, 1)).permute(0, 2, 1)
                gpt2_outputs = self.gpt2(inputs_embeds=bert_outputs)
                logits = gpt2_outputs.logits
                token_ids = torch.argmax(logits, dim=-1)
                text = self.tokenizer.decode(token_ids[0], skip_special_tokens=True)
                print(f"📝 Decoded text: {text}")

                
                # Validate inputs_embeds shape
                if bert_outputs.size(1) != self.max_length:
                    raise ValueError(f"Expected bert_outputs sequence length {self.max_length}, got {bert_outputs.size(1)}")
                
                # Create attention mask (all ones, since inputs_embeds is fully valid)
                attention_mask = torch.ones(bert_outputs.size(0), bert_outputs.size(1), device=bert_outputs.device)
                
                # Debug: Print shapes and parameters
                print(f"Generating text: EEG shape: {eeg.shape}, Inputs_embeds shape: {bert_outputs.shape}, Attention_mask shape: {attention_mask.shape}")
                
                # Generate tokens using max_new_tokens
                generated = self.gpt2.generate(
                    inputs_embeds=bert_outputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_length,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                print(f"Generated token ids: {generated}")

                text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
                print(f"📝 Decoded text: {text}")

                #text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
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
            eeg = torch.tensor(self.data[idx]['eeg'], dtype=torch.float32)  # (num_words, channels, time_steps)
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
        # Pad EEG tensors: (num_words, channels, time_steps)
        padded_eegs = [
            F.pad(eeg, (0, 0, 0, 0, 0, max_words - eeg.shape[0]), mode='constant', value=0)
            for eeg in eegs
        ]
        # Stack padded EEGs and texts
        return torch.stack(padded_eegs), torch.stack(texts)
    except Exception as e:
        print(f"Error in eeg_collate_fn: {e}")
        raise

# Step 5: Training Function
def train_model(sentence_data, epochs=10, batch_size=8, lr=2e-5, max_length=50):
    """Fine-tune EEG-BERT model."""
    try:
        # Initialize model
        model = EEGBERTText(max_length=max_length)
        tokenizer = model.tokenizer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Create dataloader
        dataset = EEGTextDataset(sentence_data, tokenizer, max_length=max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=eeg_collate_fn)
        
        # Optimizer
        optimizer = AdamW(model.parameters(), lr=lr)
        
        # Training loop
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for eeg, text_ids in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
                eeg, text_ids = eeg.to(device), text_ids.to(device)
                
                optimizer.zero_grad()
                outputs = model(eeg, text_ids)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")
        
        # Save model
        torch.save(model.state_dict(), 'eeg_bert_finetuned.pt')
        return model
    except Exception as e:
        print(f"Error in train_model: {e}")
        raise

# Step 6: Evaluation Function
def evaluate_model(sentence_data, model_path='eeg_bert_finetuned.pt', batch_size=8, max_length=50):
    """Evaluate fine-tuned model."""
    try:
        # Initialize model
        model = EEGBERTText(max_length=max_length)
        #model.load_state_dict(torch.load(model_path, weights_only=True))
        model.load_state_dict(torch.load(model_path), strict=False)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()
        
        # Create dataloader
        dataset = EEGTextDataset(sentence_data, model.tokenizer, max_length=max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=eeg_collate_fn)
        
        # Evaluate
        bleu_scores = []
        rouge_scores = []
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        for eeg, text_ids in dataloader:
            eeg = eeg.to(device)
            true_text = model.tokenizer.batch_decode(text_ids, skip_special_tokens=True)
            
            pred_text = [model.generate_text(eeg[i:i+1], max_length=max_length) for i in range(eeg.size(0))]
            
            for true, pred in zip(true_text, pred_text):
                print(f"\n🧠 True: {true}")
                print(f"📝 Pred: {pred}")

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
    # Configuration
    pkl_path = r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_med_samples_10.pkl"
    epochs = 50
    batch_size = 8
    lr = 2e-5
    max_length = 50
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    sentence_data = load_and_group_data(pkl_path)
    print(f"Processed {len(sentence_data)} sentences")
    print(sentence_data[3])
    
    # Train model
    print("Starting training...")
    model = train_model(sentence_data, epochs=epochs, batch_size=batch_size, lr=lr, max_length=max_length)
    
    # Evaluate model
    print("Evaluating model...")
    evaluate_model(sentence_data, max_length=max_length)