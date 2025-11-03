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
from sklearn.model_selection import train_test_split


# Step 1: Load and Group Data
def load_and_group_data(pkl_path=r"C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_med_samples_10.pkl"):
    """Load pickle file, and group by sentence_idx."""
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        df = pd.DataFrame(data)
        required_keys = ['word', 'eeg', 'sentence_idx', 'word_idx']
        if not all(key in df.columns for key in required_keys):
            raise ValueError(f"Data missing required keys: {required_keys}")

        # Transpose EEG to (101, 105) for EnhancedEEGNet
        #df['eeg'] = df['eeg'].apply(lambda x: x.T)  # Shape: (101, 105)
        # Validate EEG shape
        for eeg in df['eeg']:
            if eeg.shape != (101, 105):
                raise ValueError(f"EEG sample has unexpected shape: {eeg.shape}")

        # Group by sentence_idx
        sentences = df.groupby('sentence_idx')
        sentence_data = [
            {
                'eeg': np.stack(group['eeg'].values),  # Shape: (num_words, 101, 105)
                'text': ' '.join(group['word'].tolist()),
                'words': group['word'].tolist()  # For binary classification
            }
            for idx, group in sentences
        ]

        print(f"Sample sentence: {sentence_data[0]['text']}, EEG shape: {sentence_data[0]['eeg'].shape}")
        return sentence_data, df  # Return df for pre-training

    except Exception as e:
        print(f"Error in load_and_group_data: {e}")
        raise

# Step 2: Define EnhancedEEGNet Model
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

class EnhancedEEGNet(nn.Module):
    def __init__(self, output_dim=256):
        super(EnhancedEEGNet, self).__init__()
        
        # Layer 1: Temporal Convolution
        self.conv1 = nn.Conv2d(1, 32, (1, 64))  # Input: (B, 1, 101, 105) → (B, 32, 101, 42)
        self.batchnorm1 = nn.BatchNorm2d(32, affine=False)
        self.se1 = SEBlock(32)
        
        # Layer 2: Depthwise Convolution with Multi-scale
        self.padding1 = nn.ZeroPad2d((16, 17, 0, 1))  # → (B, 32, 102, 75)
        self.conv2a = nn.Conv2d(32, 16, (2, 32))  # → (B, 16, 101, 44)
        self.conv2b = nn.Conv2d(32, 16, (2, 16))  # → (B, 16, 101, 60)
        self.batchnorm2 = nn.BatchNorm2d(32, affine=False)  # After concat: 16 + 16 = 32
        self.pooling2 = nn.MaxPool2d(2, 4)  # → (B, 32, 50, 11)
        self.se2 = SEBlock(32)
        
        # Layer 3: Separable Convolution
        self.padding2 = nn.ZeroPad2d((2, 1, 4, 3))  # → (B, 32, 57, 14)
        self.conv3 = nn.Conv2d(32, 8, (8, 4))  # → (B, 8, 50, 11)
        self.batchnorm3 = nn.BatchNorm2d(8, affine=False)
        self.pooling3 = nn.MaxPool2d((2, 4))  # → (B, 8, 12, 2)
        self.se3 = SEBlock(8)
        
        # Residual Connection
        self.res_conv = nn.Conv2d(1, 8, (1, 1), bias=False)  # Match conv3 output channels
        
        # Optional FC layer
        self.fc = nn.Linear(8 * 12 * 2, output_dim) if output_dim != 8 * 12 * 2 else None  # 8 * 12 * 2 = 192

    def forward(self, x):
        try:
            # Residual input
            residual = self.res_conv(x)
            
            # Layer 1
            x = F.elu(self.conv1(x))  # (B, 32, 101, 42)
            x = self.batchnorm1(x)
            x = self.se1(x)
            x = F.dropout(x, 0.3)
            
            # Layer 2: Multi-scale
            x = self.padding1(x)  # (B, 32, 102, 75)
            x1 = self.conv2a(x)  # (B, 16, 101, 44)
            x2 = self.conv2b(x)  # (B, 16, 101, 60)
            crop_left = (x2.size(3) - x1.size(3)) // 2
            crop_right = x2.size(3) - x1.size(3) - crop_left
            x2 = x2[:, :, :, crop_left:x2.size(3)-crop_right]  # (B, 16, 101, 44)
            x = torch.cat([x1, x2], dim=1)  # (B, 32, 101, 44)
            x = self.batchnorm2(x)
            x = F.elu(x)
            x = self.se2(x)
            x = F.dropout(x, 0.3)
            x = self.pooling2(x)  # (B, 32, 50, 11)
            
            # Layer 3
            x = self.padding2(x)  # (B, 32, 57, 14)
            x = F.elu(self.conv3(x))  # (B, 8, 50, 11)
            x = self.batchnorm3(x)
            x = self.se3(x)
            x = F.dropout(x, 0.3)
            x = self.pooling3(x)  # (B, 8, 12, 2)
            
            # Residual connection
            residual = F.interpolate(residual, size=x.shape[2:], mode='bilinear', align_corners=False)
            x = x + residual
            
            # Flatten
            x = x.view(x.size(0), -1)  # (B, 8 * 12 * 2 = 192)
            
            # Optional FC layer
            if self.fc is not None:
                x = self.fc(x)  # (B, output_dim)
            
            return x
        except Exception as e:
            print(f"Error in EnhancedEEGNet forward: {e}, Input shape: {x.shape}")
            raise

# Step 3: Pre-train EnhancedEEGNet
def pretrain_eegnet(df, epochs=20, batch_size=32, lr=0.001):
    """Pre-train EnhancedEEGNet on binary word classification."""
    try:
        # Prepare data
        X = np.stack(df['eeg'].values).astype(np.float32)  # Shape: (N, 101, 105)
        X = X.reshape(-1, 1, 101, 105)  # Shape: (N, 1, 101, 105)
        y = np.array([1 if word.lower() == 'car' else 0 for word in df['word']]).astype(np.float32)

        # Split data
        #from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

        # Initialize model
        net = EnhancedEEGNet(output_dim=1).cuda()
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

        # Training loop
        for epoch in range(epochs):
            net.train()
            running_loss = 0.0
            for i in range(0, len(X_train), batch_size):
                inputs = torch.from_numpy(X_train[i:i+batch_size]).cuda()
                labels = torch.FloatTensor(y_train[i:i+batch_size].reshape(-1, 1)).cuda()
                
                if torch.any(torch.isnan(inputs)) or torch.any(torch.isinf(inputs)):
                    print(f"NaN or inf detected in inputs at batch {i}")
                    continue
                if torch.any(torch.isnan(labels)) or torch.any(torch.isinf(labels)):
                    print(f"NaN or inf detected in labels at batch {i}")
                    continue
                
                optimizer.zero_grad()
                outputs = net(inputs)
                
                if torch.any(torch.isnan(outputs)) or torch.any(torch.isinf(outputs)):
                    print(f"NaN or inf detected in outputs at batch {i}")
                    continue
                
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            
            print(f"Pre-training Epoch {epoch+1}, Loss: {running_loss / (len(X_train) // batch_size)}")
        
        # Save pre-trained model
        torch.save(net.state_dict(), 'pretrained_enhanced_eegnet.pth')
        return net
    except Exception as e:
        print(f"Error in pretrain_eegnet: {e}")
        raise

# Step 4: Define EEG-BERT with Text Generation
class EEGBERTText(nn.Module):
    def __init__(self, cnn_output_dim=256, gpt2_dim=768, max_length=50):
        super().__init__()
        self.cnn = EnhancedEEGNet(output_dim=cnn_output_dim)
        self.pool = nn.AdaptiveAvgPool1d(max_length)  # Match text max_length
        self.fc = nn.Linear(cnn_output_dim, gpt2_dim)
        self.gpt2 = GPT2LMHeadModel.from_pretrained('gpt2')
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.dropout = nn.Dropout(0.1)
        self.max_length = max_length

    def forward(self, eeg, text_ids=None):
        try:
            # eeg: (batch, num_words, 1, 101, 105)
            batch_size, num_words = eeg.size(0), eeg.size(1)
            
            # Process each word's EEG through EnhancedEEGNet
            eeg = eeg.view(-1, 1, 101, 105)  # (batch * num_words, 1, 101, 105)
            cnn_features = self.cnn(eeg)  # (batch * num_words, cnn_output_dim)
            cnn_features = cnn_features.view(batch_size, num_words, -1)  # (batch, num_words, cnn_output_dim)
            
            # Map to GPT-2 input dimension
            gpt2_inputs = self.fc(cnn_features)  # (batch, num_words, gpt2_dim)
            gpt2_inputs = self.dropout(gpt2_inputs)
            
            # Pool to fixed size
            gpt2_inputs = self.pool(gpt2_inputs.permute(0, 2, 1)).permute(0, 2, 1)  # (batch, max_length, gpt2_dim)

            # Validate shapes
            if text_ids is not None and gpt2_inputs.size(1) != text_ids.size(1):
                raise ValueError(f"Sequence length mismatch: gpt2_inputs {gpt2_inputs.size(1)} vs text_ids {text_ids.size(1)}")
            
            # Feed to GPT-2
            gpt2_outputs = self.gpt2(inputs_embeds=gpt2_inputs, labels=text_ids)
            
            return gpt2_outputs
        except Exception as e:
            print(f"Error in EEGBERTText forward: {e}, EEG shape: {eeg.shape}, Text_ids shape: {text_ids.shape if text_ids is not None else 'None'}")
            raise

    def generate_text(self, eeg, max_length=50):
        """Generate text from EEG."""
        try:
            with torch.no_grad():
                # eeg: (batch, num_words, 1, 101, 105)
                cnn_features = self.cnn(eeg.view(-1, 1, 101, 105))
                cnn_features = cnn_features.view(eeg.size(0), eeg.size(1), -1)
                gpt2_inputs = self.fc(cnn_features)
                gpt2_inputs = self.pool(gpt2_inputs.permute(0, 2, 1)).permute(0, 2, 1)
                
                # Validate inputs_embeds shape
                if gpt2_inputs.size(1) != self.max_length:
                    raise ValueError(f"Expected gpt2_inputs sequence length {self.max_length}, got {gpt2_inputs.size(1)}")
                
                # Create attention mask
                attention_mask = torch.ones(gpt2_inputs.size(0), gpt2_inputs.size(1), device=gpt2_inputs.device)
                
                # Generate tokens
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

# Step 5: Create Dataset
class EEGTextDataset(Dataset):
    def __init__(self, sentence_data, tokenizer, max_length=50):
        self.data = sentence_data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        try:
            eeg = torch.tensor(self.data[idx]['eeg'], dtype=torch.float32)  # (num_words, 101, 105)
            eeg = eeg.unsqueeze(1)  # (num_words, 1, 101, 105)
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
        # Pad EEG tensors: (num_words, 1, 101, 105)
        padded_eegs = [
            F.pad(eeg, (0, 0, 0, 0, 0, 0, 0, max_words - eeg.shape[0]), mode='constant', value=0)
            for eeg in eegs
        ]
        return torch.stack(padded_eegs), torch.stack(texts)
    except Exception as e:
        print(f"Error in eeg_collate_fn: {e}")
        raise

# Step 6: Training Function
def train_model(sentence_data, epochs=10, batch_size=8, lr=2e-5, max_length=50):
    """Fine-tune EEG-BERT model."""
    try:
        # Initialize model
        model = EEGBERTText(max_length=max_length)
        tokenizer = model.tokenizer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained EnhancedEEGNet weights
        pretrained_dict = torch.load('pretrained_enhanced_eegnet.pth')
        model_dict = model.cnn.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and not k.startswith('fc')}
        model_dict.update(pretrained_dict)
        model.cnn.load_state_dict(model_dict)
        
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

# Step 7: Evaluation Function
def evaluate_model(sentence_data, model_path='eeg_bert_finetuned.pt', batch_size=8, max_length=50):
    """Evaluate fine-tuned model."""
    try:
        # Initialize model
        model = EEGBERTText(max_length=max_length)
        model.load_state_dict(torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu'), strict=False)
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
    epochs = 1
    batch_size = 8
    lr = 2e-5
    max_length = 50
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    sentence_data, df = load_and_group_data(pkl_path)
    print(f"Processed {len(sentence_data)} sentences")
    
    # Pre-train EnhancedEEGNet
    print("Pre-training EnhancedEEGNet...")
    pretrain_eegnet(df, epochs=20, batch_size=32, lr=0.001)
    
    # Train model
    print("Starting training...")
    model = train_model(sentence_data, epochs=epochs, batch_size=batch_size, lr=lr, max_length=max_length)
    
    # Evaluate model
    print("Evaluating model...")
    evaluate_model(sentence_data, max_length=max_length)