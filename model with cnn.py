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
from nltk.translate.meteor_score import meteor_score
import nltk

# Download WordNet for METEOR
# nltk.download('wordnet')

def load_and_group_data(pkl_path=r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_med_samples_10.pkl"):
    """Load pickle file, and group by sentence_idx."""
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        df = pd.DataFrame(data)
        required_keys = ['word', 'eeg', 'sentence_idx', 'word_idx']
        if not all(key in df.columns for key in required_keys):
            raise ValueError(f"Data missing required keys: {required_keys}")

        df['eeg'] = df['eeg'].apply(lambda x: x.T)
        sentences = df.groupby('sentence_idx')
        sentence_data = [
            {
                'eeg': np.stack(group['eeg'].values),  # Shape: (num_words, 105, median_len)
                'text': ' '.join(group['word'].tolist())
            }
            for idx, group in sentences
        ]
        print(f"Sample sentence: {sentence_data[0]['text']}, EEG shape: {sentence_data[0]['eeg'].shape}")
        print(f"EEG time_steps: {sentence_data[0]['eeg'].shape[2]}")  # Debug print
        return sentence_data

    except Exception as e:
        print(f"Error in load_and_group_data: {e}")
        raise

class EEGCNN(nn.Module):
    def __init__(self, num_channels=105, output_dim=768, time_steps=101):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=num_channels, out_channels=64, kernel_size=5)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, stride=1, dilation=2, padding=4)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        
        def compute_conv_output_size(input_size):
            size = input_size
            size = (size - 5 + 1) // 2  # conv1 + pool
            size = (size - 5 + 2 * 4 + 1) // 2  # conv2 (dilation=2, padding=4) + pool
            size = (size - 3 + 2 * 1 + 1) // 2  # conv3 + pool
            size = (size - 3 + 2 * 1 + 1) // 2  # conv4 + pool
            return size
        
        conv_output_size = compute_conv_output_size(time_steps)
        flattened_size = 512 * conv_output_size
        print(f"Debug: conv_output_size={conv_output_size}, flattened_size={flattened_size}")  # Debug print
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
            print(f"Debug: pre-fc shape: {x.shape}")  # Debug print
            x = self.fc(x)
            return x
        except Exception as e:
            print(f"Error in EEGCNN forward: {e}, Input shape: {x.shape}")
            raise

class EEGBERTText(nn.Module):
    def __init__(self, cnn_output_dim=768, bert_hidden_dim=768, gpt2_dim=768, max_length=50):
        super().__init__()
        self.cnn = EEGCNN(num_channels=105, output_dim=cnn_output_dim, time_steps=101)
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(0.1)
        
        # Attention layer for aggregation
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
            print(f"Debug: cnn_features shape: {cnn_features.shape}")  # Debug print
            cnn_features = cnn_features.view(batch_size, num_words, -1)  # (batch, num_words, 768)
            
            # Apply dropout and feed to BERT
            bert_inputs = self.dropout(cnn_features)  # (batch, num_words, 768)
            print(f"Debug: bert_inputs shape: {bert_inputs.shape}")  # Debug print
            bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state  # (batch, num_words, 768)
            
            # Attention-based aggregation
            bert_outputs = bert_outputs.permute(1, 0, 2)  # (num_words, batch, 768)
            # Create attention mask based on EEG padding
            attn_mask = (eeg.sum(dim=(1, 2)) != 0).float()  # (batch * num_words,) -> (batch, num_words)
            attn_mask = attn_mask.view(batch_size, num_words)  # (batch, num_words)
            print(f"Debug: attn_mask shape: {attn_mask.shape}")  # Debug print
            attn_output, _ = self.attention(bert_outputs, bert_outputs, bert_outputs, key_padding_mask=(1 - attn_mask).bool())
            attn_output = self.layer_norm(attn_output)  # (num_words, batch, 768)
            gpt2_inputs = attn_output.permute(1, 0, 2)  # (batch, num_words, 768)
            
            # Truncate or pad to max_length
            if gpt2_inputs.size(1) > self.max_length:
                gpt2_inputs = gpt2_inputs[:, :self.max_length, :]
            elif gpt2_inputs.size(1) < self.max_length:
                padding = torch.zeros(batch_size, self.max_length - gpt2_inputs.size(1), gpt2_inputs.size(2), device=eeg.device)
                print(f"Debug: padding shape: {padding.shape}")  # Debug print
                gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
            
            # Feed to GPT-2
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
                cnn_features = self.cnn(eeg)  # (batch * num_words, 768)
                cnn_features = cnn_features.view(batch_size, num_words, -1)  # (batch, num_words, 768)
                bert_inputs = self.dropout(cnn_features)
                bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
                
                # Attention-based aggregation
                bert_outputs = bert_outputs.permute(1, 0, 2)
                attn_mask = (eeg.sum(dim=(1, 2)) != 0).float()  # Detect padding
                attn_mask = attn_mask.view(batch_size, num_words)
                attn_output, _ = self.attention(bert_outputs, bert_outputs, bert_outputs, key_padding_mask=(1 - attn_mask).bool())
                attn_output = self.layer_norm(attn_output)
                gpt2_inputs = attn_output.permute(1, 0, 2)
                
                # Truncate or pad to max_length
                if gpt2_inputs.size(1) > self.max_length:
                    gpt2_inputs = gpt2_inputs[:, :self.max_length, :]
                elif gpt2_inputs.size(1) < self.max_length:
                    padding = torch.zeros(batch_size, self.max_length - gpt2_inputs.size(1), gpt2_inputs.size(2), device=eeg.device)
                    print(f"Debug: padding shape: {padding.shape}")  # Debug print
                    gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
                
                # Generate text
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
            print(f"Debug: idx={idx}, eeg shape={eeg.shape}, text_tokens shape={text_tokens['input_ids'].shape}")  # Debug print
            return eeg, text_tokens['input_ids'].squeeze()
        except Exception as e:
            print(f"Error in EEGTextDataset __getitem__: {e}, Index: {idx}")
            raise

def eeg_collate_fn(batch):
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

def train_model(sentence_data, epochs=10, batch_size=8, lr=2e-5, max_length=50):
    try:
        model = EEGBERTText(max_length=max_length)
        tokenizer = model.tokenizer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        dataset = EEGTextDataset(sentence_data, tokenizer, max_length=max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=eeg_collate_fn)
        
        optimizer = AdamW(model.parameters(), lr=lr)
        
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for eeg, text_ids in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
                eeg, text_ids = eeg.to(device), text_ids.to(device)
                print(f"Debug: eeg shape: {eeg.shape}, text_ids shape: {text_ids.shape}")  # Debug print
                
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

def evaluate_model(sentence_data, model_path='eeg_bert_finetuned.pt', batch_size=8, max_length=50):
    try:
        model = EEGBERTText(max_length=max_length)
        model.load_state_dict(torch.load(model_path), strict=False)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()
        
        dataset = EEGTextDataset(sentence_data, model.tokenizer, max_length=max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=eeg_collate_fn)
        
        bleu_scores = []
        rouge_scores = []
        # meteor_scores = []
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
                # meteor = meteor_score([true.split()], pred.split())
                
                bleu_scores.append(bleu)
                rouge_scores.append(rouge)
                # meteor_scores.append(meteor)
        
        avg_bleu = sum(bleu_scores) / len(bleu_scores)
        avg_rouge1 = sum(r['rouge1'].fmeasure for r in rouge_scores) / len(rouge_scores)
        avg_rougeL = sum(r['rougeL'].fmeasure for r in rouge_scores) / len(rouge_scores)
        # avg_meteor = sum(meteor_scores) / len(meteor_scores)
        
        print(f"Average BLEU: {avg_bleu:.4f}")
        print(f"Average ROUGE-1: {avg_rouge1:.4f}")
        print(f"Average ROUGE-L: {avg_rougeL:.4f}")
        # print(f"Average METEOR: {avg_meteor:.4f}")
    except Exception as e:
        print(f"Error in evaluate_model: {e}")
        raise

if __name__ == "__main__":
    pkl_path = r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_med_samples_YAC.pkl"
    epochs = 1
    batch_size = 8
    lr = 2e-5
    max_length = 50
    
    print("Loading and preprocessing data...")
    sentence_data = load_and_group_data(pkl_path)
    print(f"Processed {len(sentence_data)} sentences")
    #print(sentence_data[3])
    
    print("Starting training...")
    model = train_model(sentence_data, epochs=epochs, batch_size=batch_size, lr=lr, max_length=max_length)
    
    print("Evaluating model...")
    evaluate_model(sentence_data, max_length=max_length)