import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertModel, GPT2LMHeadModel, GPT2Tokenizer
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score
import nltk

def load_and_group_data(pkl_path):
    """Load pickle file, group by sentence_idx, and compute time_steps."""
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        df = pd.DataFrame(data)
        required_keys = ['word', 'eeg', 'sentence_idx', 'word_idx']
        if not all(key in df.columns for key in required_keys):
            raise ValueError(f"Data missing required keys: {required_keys}")

        # Debug: Inspect the first few EEG entries
        print("Debug: Sample EEG shapes before transposition:")
        for i in range(min(5, len(df))):
            eeg = df['eeg'].iloc[i]
            print(f"  EEG[{i}]: type={type(eeg)}, shape={eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")

        # Transpose EEG data, assuming original shape is (time_steps, channels)
        df['eeg'] = df['eeg'].apply(lambda x: x.T if hasattr(x, 'T') and len(x.shape) == 2 else x)
        
        # Debug: Inspect EEG shapes after transposition
        print("Debug: Sample EEG shapes after transposition:")
        for i in range(min(5, len(df))):
            eeg = df['eeg'].iloc[i]
            print(f"  EEG[{i}]: type={type(eeg)}, shape={eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")

        sentences = df.groupby('sentence_idx')
        
        # Compute time_steps across all EEG samples
        time_steps_list = []
        for idx, group in sentences:
            for eeg in group['eeg']:
                if hasattr(eeg, 'shape') and len(eeg.shape) >= 2:
                    # Assume EEG is (channels, time_steps) or (num_words, channels, time_steps)
                    time_steps_list.append(eeg.shape[-1])
                else:
                    print(f"Warning: Invalid EEG shape in sentence {idx}: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
        
        if not time_steps_list:
            raise ValueError("No valid EEG data found to compute time_steps")
        
        time_steps = max(time_steps_list)  # Use maximum time_steps for consistency
        print(f"Debug: Detected time_steps values: {set(time_steps_list)}")
        print(f"Debug: Using time_steps={time_steps}")

        sentence_data = []
        for idx, group in sentences:
            eeg_data = group['eeg'].values
            # Stack EEG data, padding/truncating to time_steps
            eeg_list = []
            for eeg in eeg_data:
                if not hasattr(eeg, 'shape') or len(eeg.shape) < 2:
                    print(f"Warning: Skipping invalid EEG in sentence {idx}: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
                    continue
                # Ensure EEG is (channels, time_steps)
                if len(eeg.shape) == 3:
                    eeg = eeg[0]  # If 3D, take first word (adjust based on data)
                current_time_steps = eeg.shape[-1]
                if current_time_steps < time_steps:
                    pad_width = ((0, 0), (0, time_steps - current_time_steps))
                    eeg = np.pad(eeg, pad_width, mode='constant', constant_values=0)
                elif current_time_steps > time_steps:
                    eeg = eeg[:, :time_steps]
                eeg_list.append(eeg)
            
            if not eeg_list:
                print(f"Warning: No valid EEG data for sentence {idx}. Skipping.")
                continue
            
            eeg_data = np.stack(eeg_list)  # Shape: (num_words, channels, time_steps)
            sentence_data.append({
                'eeg': eeg_data,
                'text': ' '.join(group['word'].tolist())
            })
        
        if not sentence_data:
            raise ValueError("No valid sentence data processed")
        
        print(f"Sample sentence: {sentence_data[0]['text']}, EEG shape: {sentence_data[0]['eeg'].shape}")
        print(f"Computed time_steps: {time_steps}")
        return sentence_data, time_steps

    except Exception as e:
        print(f"Error in load_and_group_data: {e}")
        raise

class EEGCNN(nn.Module):
    def __init__(self, num_channels=105, output_dim=768, time_steps=None):
        super().__init__()
        if time_steps is None:
            raise ValueError("time_steps must be provided to EEGCNN")
        
        self.time_steps = time_steps
        self.conv1 = nn.Conv1d(in_channels=num_channels, out_channels=64, kernel_size=5)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, dilation=2, padding=4)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        
        # Dynamically compute convolutional output size
        def compute_conv_output_size(input_size):
            size = input_size
            size = (size - 5 + 1) // 2  # conv1 + pool
            size = (size - 5 + 2 * 4 + 1) // 2  # conv2 (dilation=2, padding=4) + pool
            size = (size - 3 + 2 * 1 + 1) // 2  # conv3 + pool
            size = (size - 3 + 2 * 1 + 1) // 2  # conv4 + pool
            return size
        
        conv_output_size = compute_conv_output_size(time_steps)
        if conv_output_size <= 0:
            raise ValueError(f"Computed conv_output_size is {conv_output_size}. Adjust time_steps or CNN architecture.")
        
        flattened_size = 512 * conv_output_size
        print(f"Debug: time_steps={time_steps}, conv_output_size={conv_output_size}, flattened_size={flattened_size}")
        self.fc = nn.Linear(flattened_size, output_dim)  # Output 768 features to match BERT

    def forward(self, x):
        try:
            x = self.relu(self.conv1(x))
            x = self.pool(x)
            x = self.relu(self.conv2(x))
            x = self.pool(x)
            x = self.relu(self.conv3(x))
            x = self.pool(x)
            x = self.relu(self.conv4(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            print(f"Debug: pre-fc shape: {x.shape}")
            x = self.fc(x)
            return x
        except Exception as e:
            print(f"Error in EEGCNN forward: {e}, Input shape: {x.shape}")
            raise

class EEGBERTText(nn.Module):
    def __init__(self, cnn_output_dim=768, bert_hidden_dim=768, gpt2_dim=768, max_length=50, time_steps=None):
        super().__init__()
        self.cnn = EEGCNN(num_channels=105, output_dim=cnn_output_dim, time_steps=time_steps)
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.1)
        self.attention = nn.MultiheadAttention(embed_dim=bert_hidden_dim, num_heads=8, dropout=0.1)
        self.layer_norm = nn.LayerNorm(bert_hidden_dim)
        self.gpt2 = GPT2LMHeadModel.from_pretrained('gpt2')
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length

    def forward(self, eeg, text_ids=None):
        try:
            batch_size, num_words = eeg.size(0), eeg.size(1)
            eeg = eeg.view(-1, eeg.size(2), eeg.size(3))  # (batch * num_words, channels, time_steps)
            cnn_features = self.cnn(eeg)  # (batch * num_words, cnn_output_dim=768)
            cnn_features = cnn_features.view(batch_size, num_words, -1)  # (batch, num_words, 768)
            
            bert_inputs = self.dropout(cnn_features)
            bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
            
            bert_outputs = bert_outputs.permute(1, 0, 2)
            attn_mask = (eeg.sum(dim=(1, 2)) != 0).float()
            attn_mask = attn_mask.view(batch_size, num_words)
            attn_output, _ = self.attention(bert_outputs, bert_outputs, bert_outputs, key_padding_mask=(1 - attn_mask).bool())
            attn_output = self.layer_norm(attn_output)
            gpt2_inputs = attn_output.permute(1, 0, 2)
            
            if gpt2_inputs.size(1) > self.max_length:
                gpt2_inputs = gpt2_inputs[:, :self.max_length, :]
            elif gpt2_inputs.size(1) < self.max_length:
                padding = torch.zeros(batch_size, self.max_length - gpt2_inputs.size(1), gpt2_inputs.size(2), device=eeg.device)
                gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
            
            gpt2_outputs = self.gpt2(inputs_embeds=gpt2_inputs, labels=text_ids)
            return gpt2_outputs
        except Exception as e:
            print(f"Error in EEGBERTText forward: {e}, EEG shape: {eeg.shape}, Text_ids shape: {text_ids.shape if text_ids is not None else 'None'}")
            raise

    def generate_text(self, eeg, max_length=50):
        try:
            with torch.no_grad():
                batch_size, num_words = eeg.size(0), eeg.size(1)
                eeg = eeg.view(-1, eeg.size(2), eeg.size(3))
                cnn_features = self.cnn(eeg)
                cnn_features = cnn_features.view(batch_size, num_words, -1)
                bert_inputs = self.dropout(cnn_features)
                bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
                
                bert_outputs = bert_outputs.permute(1, 0, 2)
                attn_mask = (eeg.sum(dim=(1, 2)) != 0).float()
                attn_mask = attn_mask.view(batch_size, num_words)
                attn_output, _ = self.attention(bert_outputs, bert_outputs, bert_outputs, key_padding_mask=(1 - attn_mask).bool())
                attn_output = self.layer_norm(attn_output)
                gpt2_inputs = attn_output.permute(1, 0, 2)
                
                if gpt2_inputs.size(1) > self.max_length:
                    gpt2_inputs = gpt2_inputs[:, :self.max_length, :]
                elif gpt2_inputs.size(1) < self.max_length:
                    padding = torch.zeros(batch_size, self.max_length - gpt2_inputs.size(1), gpt2_inputs.size(2), device=eeg.device)
                    gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
                
                attention_mask = torch.ones(batch_size, self.max_length, device=eeg.device)
                generated = self.gpt2.generate(
                    inputs_embeds=gpt2_inputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_length,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
                print(f"📝 Decoded text: {text}")
            return text
        except Exception as e:
            print(f"Error in generate_text: {e}, EEG shape: {eeg.shape}")
            raise

class EEGTextDataset(Dataset):
    def __init__(self, sentence_data, tokenizer, max_length=50, time_steps=None):
        self.data = sentence_data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.time_steps = time_steps

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        try:
            eeg = self.data[idx]['eeg']  # Shape: (num_words, channels, time_steps)
            # Ensure EEG signals match self.time_steps
            num_words, channels, current_time_steps = eeg.shape
            if current_time_steps < self.time_steps:
                pad_width = ((0, 0), (0, 0), (0, self.time_steps - current_time_steps))
                eeg = np.pad(eeg, pad_width, mode='constant', constant_values=0)
            elif current_time_steps > self.time_steps:
                eeg = eeg[:, :, :self.time_steps]
            
            eeg = torch.tensor(eeg, dtype=torch.float32)
            text = self.data[idx]['text']
            text_tokens = self.tokenizer(text, return_tensors='pt', max_length=self.max_length, padding='max_length', truncation=True)
            print(f"Debug: idx={idx}, eeg shape={eeg.shape}, text_tokens shape={text_tokens['input_ids'].shape}")
            return eeg, text_tokens['input_ids'].squeeze()
        except Exception as e:
            print(f"Error in EEGTextDataset __getitem__: {e}, Index: {idx}")
            raise

def eeg_collate_fn(batch):
    """Collate function for EEGTextDataset to pad EEG tensors and stack text tokens."""
    try:
        eegs, texts = zip(*batch)
        # Find the maximum number of words in the batch
        max_words = max(eeg.shape[0] for eeg in eegs)
        
        # Pad EEG tensors to have the same num_words
        padded_eegs = [
            F.pad(eeg, (0, 0, 0, 0, 0, max_words - eeg.shape[0]), mode='constant', value=0)
            for eeg in eegs
        ]
        
        # Stack EEG and text tensors
        eeg_batch = torch.stack(padded_eegs)  # Shape: (batch_size, max_words, channels, time_steps)
        text_batch = torch.stack(texts)       # Shape: (batch_size, max_length)
        
        print(f"Debug: eeg_batch shape={eeg_batch.shape}, text_batch shape={text_batch.shape}")
        return eeg_batch, text_batch
    except Exception as e:
        print(f"Error in eeg_collate_fn: {e}")
        raise

def train_model(sentence_data, time_steps, epochs=10, batch_size=8, lr=2e-5, max_length=50):
    try:
        model = EEGBERTText(max_length=max_length, time_steps=time_steps)
        tokenizer = model.tokenizer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        dataset = EEGTextDataset(sentence_data, tokenizer, max_length=max_length, time_steps=time_steps)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=eeg_collate_fn)
        
        optimizer = AdamW(model.parameters(), lr=lr)
        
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
        
        torch.save(model.state_dict(), 'eeg_bert_finetuned.pt')
        return model
    except Exception as e:
        print(f"Error in train_model: {e}")
        raise

# Download WordNet for METEOR
nltk.download('wordnet')

def evaluate_model(sentence_data, time_steps, model_path='eeg_bert_finetuned.pt', batch_size=8, max_length=50):
    """Evaluate the trained EEGBERTText model using BLEU, ROUGE, and METEOR metrics."""
    try:
        # Initialize model and tokenizer
        model = EEGBERTText(max_length=max_length, time_steps=time_steps)
        model.load_state_dict(torch.load(model_path), strict=False)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()
        
        # Create dataset and dataloader
        dataset = EEGTextDataset(sentence_data, model.tokenizer, max_length=max_length, time_steps=time_steps)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=eeg_collate_fn)
        
        # Initialize evaluation metrics
        bleu_scores = []
        rouge_scores = []
        meteor_scores = []
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        # Evaluate model
        for eeg, text_ids in tqdm(dataloader, desc="Evaluating"):
            eeg = eeg.to(device)
            true_text = model.tokenizer.batch_decode(text_ids, skip_special_tokens=True)
            
            # Generate predictions
            pred_text = [model.generate_text(eeg[i:i+1], max_length=max_length) for i in range(eeg.size(0))]
            
            # Compute metrics for each prediction
            for true, pred in zip(true_text, pred_text):
                print(f"\n🧠 True: {true}")
                print(f"📝 Pred: {pred}")
                
                # Handle empty or invalid predictions
                if not pred.strip() or not true.strip():
                    print("Warning: Empty true or predicted text. Skipping metrics.")
                    continue
                
                bleu = sentence_bleu([true.split()], pred.split())
                rouge = scorer.score(true, pred)
                meteor = meteor_score([true.split()], pred.split())
                
                bleu_scores.append(bleu)
                rouge_scores.append(rouge)
                meteor_scores.append(meteor)
        
        # Compute average metrics
        if not bleu_scores:
            print("No valid predictions for evaluation.")
            return
        
        avg_bleu = sum(bleu_scores) / len(bleu_scores)
        avg_rouge1 = sum(r['rouge1'].fmeasure for r in rouge_scores) / len(rouge_scores)
        avg_rougeL = sum(r['rougeL'].fmeasure for r in rouge_scores) / len(rouge_scores)
        avg_meteor = sum(meteor_scores) / len(meteor_scores)
        
        print(f"Average BLEU: {avg_bleu:.4f}")
        print(f"Average ROUGE-1: {avg_rouge1:.4f}")
        print(f"Average ROUGE-L: {avg_rougeL:.4f}")
        print(f"Average METEOR: {avg_meteor:.4f}")
        
    except Exception as e:
        print(f"Error in evaluate_model: {e}")
        raise

if __name__ == "__main__":
    pkl_path = r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_med_samples_10.pkl"
    epochs = 1
    batch_size = 8
    lr = 2e-5
    max_length = 50
    
    print("Loading and preprocessing data...")
    sentence_data, time_steps = load_and_group_data(pkl_path)
    print(f"Processed {len(sentence_data)} sentences with time_steps={time_steps}")
    print(sentence_data[3])
    
    print("Starting training...")
    model = train_model(sentence_data, time_steps, epochs=epochs, batch_size=batch_size, lr=lr, max_length=max_length)
    
    print("Evaluating model...")
    evaluate_model(sentence_data, max_length=max_length, time_steps=time_steps)  # Update evaluate_model similarly if needed