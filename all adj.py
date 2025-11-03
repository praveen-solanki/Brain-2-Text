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
import logging
import uuid
from typing import List, Dict, Tuple, Optional
import os
from sklearn.model_selection import train_test_split
import random

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration dictionary
CONFIG = {
    'data': {
        'pkl_path': "Complete/resampled_40percent.pkl",
        'required_keys': ['word', 'eeg', 'sentence_idx', 'word_idx', 'file'],
    },
    'model': {
        'num_channels': 105,
        'cnn_output_dim': 768,
        'bert_hidden_dim': 768,
        'gpt2_dim': 768,
        'max_length': None,  # Will be set dynamically
        'cnn_layers': [
            {'out_channels': 64, 'kernel_size': 3, 'stride': 1, 'dilation': 1, 'padding': 1},
            {'out_channels': 128, 'kernel_size': 5, 'stride': 1, 'dilation': 2, 'padding': 4},
            {'out_channels': 256, 'kernel_size': 7, 'stride': 1, 'dilation': 1, 'padding': 3},
            {'out_channels': 512, 'kernel_size': 3, 'stride': 1, 'dilation': 4, 'padding': 4},
            {'out_channels': 1024, 'kernel_size': 5, 'stride': 1, 'dilation': 2, 'padding': 4},
        ],
        'pool_kernel_size': 2,
        'pool_stride': 2,
        'dropout': 0.1,
        'num_heads': 8,
        'bert_model': 'bert-base-uncased',
        'gpt2_model': 'gpt2',
    },
    'training': {
        'epochs': 100,
        'batch_size': 16,
        'learning_rate': 5e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': 'eeg_bert_finetuned.pt',
        'weight_decay': 0.01,  # Added for L2 regularization
    },
    'evaluation': {
        'batch_size': 16,
        'max_length': None,  # Will be set dynamically
        'metrics': ['bleu', 'rouge1', 'rougeL', 'meteor', 'accuracy'],
    },
}

def setup_nltk():
    """Download required NLTK data."""
    try:
        nltk.download('wordnet', quiet=True)
        logger.info("NLTK WordNet downloaded successfully")
    except Exception as e:
        logger.error(f"Failed to download NLTK WordNet: {e}")
        raise

def compute_max_length(sentence_data: List[Dict], tokenizer, max_cap: int = 512, min_length: int = 10, percentile: float = 100.0) -> int:
    """Compute dynamic max_length based on tokenized sentence lengths."""
    try:
        if not sentence_data:
            logger.warning("Empty sentence data. Using default max_length=50.")
            return 50
        
        token_lengths = []
        for s in sentence_data:
            text = s['text']
            tokens = tokenizer(text, truncation=True, max_length=max_cap)['input_ids']
            token_lengths.append(len(tokens))
        
        if not token_lengths:
            logger.warning("No valid tokenized sentences. Using default max_length=50.")
            return 50
        
        max_length = int(np.percentile(token_lengths, percentile))
        max_length = max(min_length, min(max_length, max_cap))
        
        logger.info(f"Token length statistics: min={min(token_lengths)}, max={max(token_lengths)}, "
                    f"mean={np.mean(token_lengths):.2f}, {percentile}th percentile={max_length}")
        
        return max_length
    except Exception as e:
        logger.error(f"Error computing max_length: {e}. Using default max_length=50.")
        return 50

def normalize_eeg(eeg: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Normalize EEG data to target shape (num_words, channels, time_steps)."""
    try:
        if not hasattr(eeg, 'shape'):
            raise ValueError("EEG data must be a numpy array")
        
        channels, time_steps = target_shape
        if len(eeg.shape) == 2:
            eeg = eeg[np.newaxis, :, :]  # Add num_words dimension
        elif len(eeg.shape) == 3:
            pass
        else:
            raise ValueError(f"Unsupported EEG shape: {eeg.shape}")
        
        num_words, current_channels, current_time_steps = eeg.shape
        
        if current_channels < channels:
            eeg = np.pad(eeg, ((0, 0), (0, channels - current_channels), (0, 0)), mode='constant', constant_values=0)
        elif current_channels > channels:
            eeg = eeg[:, :channels, :]
        
        if current_time_steps < time_steps:
            eeg = np.pad(eeg, ((0, 0), (0, 0), (0, time_steps - current_time_steps)), mode='constant', constant_values=0)
        elif current_time_steps > time_steps:
            eeg = eeg[:, :, :time_steps]
        
        logger.debug(f"Normalized EEG shape: {eeg.shape}")
        return eeg
    except Exception as e:
        logger.error(f"Error normalizing EEG data: {e}, shape: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
        raise

def load_and_group_data(pkl_path: str, config: Dict) -> Tuple[List[Dict], int]:
    """Load pickle file, group by sentence_idx, include user_id from file field, and compute time_steps."""
    try:
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"Pickle file not found at {pkl_path}")
        
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        df = pd.DataFrame(data)
        if not all(key in df.columns for key in config['data']['required_keys']):
            raise ValueError(f"Data missing required keys: {config['data']['required_keys']}")
        
        # Extract user_id from the last three characters of the 'file' field
        df['user_id'] = df['file'].str[-3:]
        logger.info(f"Unique users: {df['user_id'].unique()}")
        
        sentences = df.groupby('sentence_idx')
        time_steps_list = []
        for idx, group in sentences:
            for eeg in group['eeg']:
                eeg = eeg.T
                if hasattr(eeg, 'shape') and len(eeg.shape) >= 2:
                    time_steps_list.append(eeg.shape[-1])
                else:
                    logger.warning(f"Invalid EEG shape in sentence {idx}: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
        
        if not time_steps_list:
            raise ValueError("No valid EEG data found to compute time_steps")
        
        time_steps = max(time_steps_list)
        logger.info(f"Detected time_steps values: {set(time_steps_list)}, using time_steps={time_steps}")
        
        sentence_data = []
        for idx, group in sentences:
            eeg_data = group['eeg'].values
            user_ids = group['user_id'].values
            eeg_list = []
            for eeg, user_id in zip(eeg_data, user_ids):
                try:
                    eeg_normalized = normalize_eeg(eeg, (config['model']['num_channels'], time_steps))
                    eeg_list.append(eeg_normalized)
                except Exception as e:
                    logger.warning(f"Skipping invalid EEG in sentence {idx}: {e}")
                    continue
            
            if not eeg_list:
                logger.warning(f"No valid EEG data for sentence {idx}. Skipping.")
                continue
            
            eeg_data = np.concatenate(eeg_list, axis=0) if len(eeg_list) > 1 else eeg_list[0]
            if len(eeg_data.shape) == 2:
                eeg_data = eeg_data[np.newaxis, :, :]
            sentence_data.append({
                'eeg': eeg_data,
                'text': ' '.join(group['word'].tolist()),
                'user_id': user_ids[0]  # Store the first user_id (or handle multiple users differently if needed)
            })
        
        if not sentence_data:
            raise ValueError("No valid sentence data processed")
        
        logger.info(f"Processed {len(sentence_data)} sentences")
        logger.debug(f"Sample sentence: {sentence_data[0]['text']}, EEG shape: {sentence_data[0]['eeg'].shape}, User: {sentence_data[0]['user_id']}")
        return sentence_data, time_steps
    except Exception as e:
        logger.error(f"Error in load_and_group_data: {e}")
        raise

def split_data(sentence_data: List[Dict], train_ratio: float = 0.8) -> Tuple[List[Dict], List[Dict]]:
    """Split sentence data into training and test sets based on user_id, fallback to sentence-based if one user."""
    try:
        if not sentence_data:
            raise ValueError("sentence_data is empty")
        if not (0 < train_ratio < 1.0):
            raise ValueError("train_ratio must be between 0 and 1")
        
        # Extract unique user_ids
        user_ids = list(set(d['user_id'] for d in sentence_data))
        logger.info(f"Total unique users: {len(user_ids)}, User IDs: {user_ids}")
        
        if len(user_ids) <= 1:
            logger.warning("Only one unique user found. Falling back to sentence-based split.")
            train_data, test_data = train_test_split(sentence_data, train_size=train_ratio, random_state=42)
        else:
            # Split users into train and test
            train_users, test_users = train_test_split(user_ids, train_size=train_ratio, random_state=42)
            logger.info(f"Train users: {len(train_users)}, Test users: {len(test_users)}")
            
            # Assign sentences to train/test based on user_id
            train_data = [d for d in sentence_data if d['user_id'] in train_users]
            test_data = [d for d in sentence_data if d['user_id'] in test_users]
        
        logger.info(f"Split data: {len(train_data)} training and {len(test_data)} test sentences")
        return train_data, test_data
    except Exception as e:
        logger.error(f"Error in split_data: {e}")
        raise

class DynamicEEGConv(nn.Module):
    """Dynamic 1D Convolutional Neural Network for EEG processing."""
    def __init__(self, num_channels: int, output_dim: int, time_steps: int, layer_configs: List[Dict], pool_kernel_size: int, pool_stride: int):
        super().__init__()
        if time_steps is None:
            raise ValueError("time_steps must be provided to DynamicEEGConv")
        
        self.time_steps = time_steps
        self.layers = nn.ModuleList()
        in_channels = num_channels
        
        for i, cfg in enumerate(layer_configs):
            conv = nn.Conv1d(
                in_channels=in_channels,
                out_channels=cfg['out_channels'],
                kernel_size=cfg['kernel_size'],
                stride=cfg.get('stride', 1),
                dilation=cfg.get('dilation', 1),
                padding=cfg.get('padding', 0)
            )
            self.layers.append(conv)
            self.layers.append(nn.BatchNorm1d(cfg['out_channels']))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(0.1))
            self.layers.append(nn.MaxPool1d(kernel_size=pool_kernel_size, stride=pool_stride))
            in_channels = cfg['out_channels']
        
        def compute_output_size(input_size: int) -> int:
            size = input_size
            for cfg in layer_configs:
                size = (size + 2 * cfg.get('padding', 0) - cfg.get('dilation', 1) * (cfg['kernel_size'] - 1) - 1) // cfg.get('stride', 1) + 1
                size = size // pool_stride
            return size
        
        conv_output_size = compute_output_size(time_steps)
        if conv_output_size <= 0:
            raise ValueError(f"Computed conv_output_size is {conv_output_size}. Adjust time_steps or layer configurations.")
        
        flattened_size = in_channels * conv_output_size
        self.fc = nn.Linear(flattened_size, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            for layer in self.layers:
                x = layer(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x
        except Exception as e:
            logger.error(f"Error in DynamicEEGConv forward: {e}, Input shape: {x.shape}")
            raise

class EEGTextModel(nn.Module):
    """EEG-to-Text model combining CNN, BERT, and GPT-2."""
    def __init__(self, config: Dict, time_steps: int):
        super().__init__()
        self.config = config
        self.time_steps = time_steps
        self.cnn = DynamicEEGConv(
            num_channels=config['model']['num_channels'],
            output_dim=config['model']['cnn_output_dim'],
            time_steps=time_steps,
            layer_configs=config['model']['cnn_layers'],
            pool_kernel_size=config['model']['pool_kernel_size'],
            pool_stride=config['model']['pool_stride']
        )
        self.bert = BertModel.from_pretrained(config['model']['bert_model'])
        self.dropout = nn.Dropout(config['model']['dropout'])
        self.attention = nn.MultiheadAttention(
            embed_dim=config['model']['bert_hidden_dim'],
            num_heads=config['model']['num_heads'],
            dropout=config['model']['dropout']
        )
        self.layer_norm = nn.LayerNorm(config['model']['bert_hidden_dim'])
        self.gpt2 = GPT2LMHeadModel.from_pretrained(config['model']['gpt2_model'])
        self.tokenizer = GPT2Tokenizer.from_pretrained(config['model']['gpt2_model'])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Add [MASK] token to tokenizer
        self.tokenizer.add_tokens(['[MASK]'])
        self.gpt2.resize_token_embeddings(len(self.tokenizer))

    def forward(self, eeg: torch.Tensor, text_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            batch_size, num_words = eeg.size(0), eeg.size(1)
            eeg = eeg.view(-1, eeg.size(2), eeg.size(3))
            cnn_features = self.cnn(eeg)
            cnn_features = cnn_features.view(batch_size, num_words, -1)
            
            bert_inputs = self.dropout(cnn_features)
            bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
            bert_outputs = bert_outputs.permute(1, 0, 2)
            
            attn_mask = (eeg.sum(dim=(1, 2)) != 0).float().view(batch_size, num_words)
            attn_output, _ = self.attention(
                bert_outputs,
                bert_outputs,
                bert_outputs,
                key_padding_mask=(1 - attn_mask).bool()
            )
            attn_output = self.layer_norm(attn_output)
            gpt2_inputs = attn_output.permute(1, 0, 2)
            
            max_length = self.config['model']['max_length']
            if gpt2_inputs.size(1) > max_length:
                gpt2_inputs = gpt2_inputs[:, :max_length, :]
            elif gpt2_inputs.size(1) < max_length:
                padding = torch.zeros(
                    batch_size, max_length - gpt2_inputs.size(1), gpt2_inputs.size(2),
                    device=eeg.device
                )
                gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
            
            gpt2_outputs = self.gpt2(inputs_embeds=gpt2_inputs, labels=text_ids)
            return gpt2_outputs
        except Exception as e:
            logger.error(f"Error in EEGTextModel forward: {e}, EEG shape: {eeg.shape}, Text_ids shape: {text_ids.shape if text_ids is not None else 'None'}")
            raise

    def generate_text(self, eeg: torch.Tensor, max_length: int, temperature: float = 1.0, top_k: int = None, top_p: float = None) -> List[str]:
        try:
            if len(eeg.shape) != 4:
                logger.error(f"Expected 4D EEG tensor, got shape {eeg.shape}")
                raise ValueError(f"Invalid EEG shape: {eeg.shape}")
            
            with torch.no_grad():
                batch_size, num_words = eeg.size(0), eeg.size(1)
                eeg = eeg.view(-1, eeg.size(2), eeg.size(3))
                cnn_features = self.cnn(eeg)
                cnn_features = cnn_features.view(batch_size, num_words, -1)
                
                bert_inputs = self.dropout(cnn_features)
                bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
                bert_outputs = bert_outputs.permute(1, 0, 2)
                
                attn_mask = (eeg.abs().sum(dim=(1, 2)) > 1e-6).float().view(batch_size, num_words)
                attn_output, _ = self.attention(
                    bert_outputs,
                    bert_outputs,
                    bert_outputs,
                    key_padding_mask=(1 - attn_mask).bool()
                )
                attn_output = self.layer_norm(attn_output)
                gpt2_inputs = attn_output.permute(1, 0, 2).to(eeg.device)
                
                attention_mask = attn_mask
                if num_words > max_length:
                    attention_mask = attention_mask[:, :max_length]
                    gpt2_inputs = gpt2_inputs[:, :max_length, :]
                elif num_words < max_length:
                    padding = torch.zeros(
                        batch_size, max_length - num_words, gpt2_inputs.size(2),
                        device=eeg.device
                    )
                    gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
                    attention_mask = torch.cat([attention_mask, torch.zeros(batch_size, max_length - num_words, device=eeg.device)], dim=1)
                
                if self.tokenizer.pad_token_id is None:
                    self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
                generated = self.gpt2.generate(
                    inputs_embeds=gpt2_inputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_length,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=True
                )
                generated = generated.view(batch_size, -1) if generated.dim() == 2 else generated
                texts = [self.tokenizer.decode(g, skip_special_tokens=True) for g in generated]
                return texts
        except Exception as e:
            logger.error(f"Error in generate_text: {e}, EEG shape: {eeg.shape}")
            raise

class EEGTextDataset(Dataset):
    """Dataset for EEG and text pairs with word masking."""
    def __init__(self, sentence_data: List[Dict], tokenizer, config: Dict, time_steps: int):
        self.data = sentence_data
        self.tokenizer = tokenizer
        self.config = config
        self.time_steps = time_steps
        self.mask_token = '[MASK]'

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            eeg = self.data[idx]['eeg']
            if len(eeg.shape) != 3:
                logger.warning(f"Unexpected EEG shape at index {idx}: {eeg.shape}. Attempting to fix.")
                eeg = normalize_eeg(eeg, (self.config['model']['num_channels'], self.time_steps))
            
            num_words, channels, current_time_steps = eeg.shape
            if current_time_steps != self.time_steps or channels != self.config['model']['num_channels']:
                eeg = normalize_eeg(eeg, (self.config['model']['num_channels'], self.time_steps))
            
            eeg = torch.tensor(eeg, dtype=torch.float32)
            text = self.data[idx]['text']
            
            # Mask 15% of words
            words = text.split()
            num_mask = int(len(words) * 0.15)
            mask_indices = random.sample(range(len(words)), num_mask)
            for i in mask_indices:
                words[i] = self.mask_token
            masked_text = ' '.join(words)
            
            text_tokens = self.tokenizer(
                masked_text,
                return_tensors='pt',
                max_length=self.config['model']['max_length'],
                padding='max_length',
                truncation=True
            )
            logger.debug(f"idx={idx}, eeg shape={eeg.shape}, text_tokens shape={text_tokens['input_ids'].shape}, masked_text={masked_text}")
            return eeg, text_tokens['input_ids'].squeeze()
        except Exception as e:
            logger.error(f"Error in EEGTextDataset __getitem__: {e}, Index: {idx}")
            raise

def eeg_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate function to pad EEG tensors and stack text tokens."""
    try:
        eegs, texts = zip(*batch)
        max_words = max(eeg.shape[0] for eeg in eegs)
        
        padded_eegs = []
        for eeg in eegs:
            if len(eeg.shape) != 3:
                logger.error(f"Invalid EEG shape in collate: {eeg.shape}")
                raise ValueError(f"Expected 3D EEG tensor, got shape {eeg.shape}")
            num_words = eeg.shape[0]
            if num_words < max_words:
                pad_shape = (0, max_words - num_words)
                eeg = F.pad(eeg, (0, 0, 0, 0, *pad_shape), mode='constant', value=0)
            padded_eegs.append(eeg)
        
        eeg_batch = torch.stack(padded_eegs)
        text_batch = torch.stack(texts)
        logger.debug(f"eeg_batch shape={eeg_batch.shape}, text_batch shape={text_batch.shape}")
        return eeg_batch, text_batch
    except Exception as e:
        logger.error(f"Error in eeg_collate_fn: {e}")
        raise

def create_dataloader(sentence_data: List[Dict], tokenizer, config: Dict, time_steps: int, is_train: bool = True) -> DataLoader:
    """Create DataLoader for training or evaluation."""
    if not sentence_data:
        raise ValueError("sentence_data is empty")
    dataset = EEGTextDataset(sentence_data, tokenizer, config, time_steps)
    batch_size = config['training']['batch_size'] if is_train else config['evaluation']['batch_size']
    shuffle = is_train
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=eeg_collate_fn,
        num_workers=0
    )

def train_model(sentence_data: List[Dict], time_steps: int, config: Dict) -> EEGTextModel:
    """Train the EEG-to-Text model with L2 regularization."""
    try:
        model = EEGTextModel(config, time_steps)
        model = model.to(config['training']['device'])
        tokenizer = model.tokenizer
        dataloader = create_dataloader(sentence_data, tokenizer, config, time_steps, is_train=True)
        
        optimizer = AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
        model.train()
        
        for epoch in range(config['training']['epochs']):
            total_loss = 0
            for eeg, text_ids in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
                eeg, text_ids = eeg.to(config['training']['device']), text_ids.to(config['training']['device'])
                optimizer.zero_grad()
                outputs = model(eeg, text_ids)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            logger.info(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
        
        torch.save(model.state_dict(), config['training']['model_save_path'])
        logger.info(f"Model saved to {config['training']['model_save_path']}")
        return model
    except Exception as e:
        logger.error(f"Error in train_model: {e}")
        raise

def compute_metrics(true_texts: List[str], pred_texts: List[str], config: Dict) -> Dict:
    """Compute evaluation metrics including BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE, METEOR, and accuracy."""
    try:
        bleu_scores = {f'bleu_{n}': [] for n in range(1, 5)}
        rouge_scores = []
        meteor_scores = []
        exact_matches = []
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        for true, pred in zip(true_texts, pred_texts):
            if not pred.strip() or not true.strip():
                logger.warning("Empty true or predicted text. Skipping metrics.")
                continue
            
            true_tokens = true.split()
            pred_tokens = pred.split()
            
            if 'bleu' in config['evaluation']['metrics']:
                for n in range(1, 5):
                    weights = tuple(1.0 / n if i < n else 0 for i in range(4))
                    bleu = sentence_bleu([true_tokens], pred_tokens, weights=weights)
                    bleu_scores[f'bleu_{n}'].append(bleu)
            
            if any(m in config['evaluation']['metrics'] for m in ['rouge1', 'rougeL']):
                rouge = scorer.score(true, pred)
                rouge_scores.append(rouge)
            
            if 'meteor' in config['evaluation']['metrics']:
                meteor = meteor_score([true_tokens], pred.split())
                meteor_scores.append(meteor)
            
            exact_matches.append(true.strip() == pred.strip())
        
        metrics = {}
        for n in range(1, 5):
            if bleu_scores[f'bleu_{n}']:
                metrics[f'bleu_{n}'] = sum(bleu_scores[f'bleu_{n}']) / len(bleu_scores[f'bleu_{n}'])
        if rouge_scores:
            metrics['rouge1'] = sum(r['rouge1'].fmeasure for r in rouge_scores) / len(rouge_scores)
            metrics['rougeL'] = sum(r['rougeL'].fmeasure for r in rouge_scores) / len(rouge_scores)
        if meteor_scores:
            metrics['meteor'] = sum(meteor_scores) / len(meteor_scores)
        if exact_matches:
            metrics['accuracy'] = sum(exact_matches) / len(exact_matches)
        
        return metrics
    except Exception as e:
        logger.error(f"Error in compute_metrics: {e}")
        raise

def evaluate_model(sentence_data: List[Dict], time_steps: int, config: Dict) -> None:
    """Evaluate the trained EEG-to-Text model."""
    try:
        model = EEGTextModel(config, time_steps)
        model.load_state_dict(torch.load(config['training']['model_save_path'], map_location=config['training']['device']), strict=False)
        model = model.to(config['training']['device'])
        model.eval()
        
        dataloader = create_dataloader(sentence_data, model.tokenizer, config, time_steps, is_train=False)
        
        all_true_texts = []
        all_pred_texts = []
        
        for eeg, text_ids in tqdm(dataloader, desc="Evaluating"):
            eeg = eeg.to(config['training']['device'])
            true_texts = model.tokenizer.batch_decode(text_ids, skip_special_tokens=True)
            pred_texts = model.generate_text(eeg, max_length=config['evaluation']['max_length'], temperature=0.8, top_k=40, top_p=0.9)
            
            for true, pred in zip(true_texts, pred_texts):
                logger.info(f"True: {true}")
                logger.info(f"Pred: {pred}")
            
            all_true_texts.extend(true_texts)
            all_pred_texts.extend(pred_texts)
        
        if not all_true_texts:
            logger.warning("No valid predictions for evaluation.")
            return
        
        metrics = compute_metrics(all_true_texts, all_pred_texts, config)
        for metric, value in metrics.items():
            logger.info(f"Average {metric.upper()}: {value:.4f}")
    except Exception as e:
        logger.error(f"Error in evaluate_model: {e}")
        raise

def main():
    """Main function to run the EEG-to-Text pipeline."""
    try:
        setup_nltk()
        sentence_data, time_steps = load_and_group_data(CONFIG['data']['pkl_path'], CONFIG)
        logger.info(f"Processed {len(sentence_data)} sentences with time_steps={time_steps}")
        
        train_data, test_data = split_data(sentence_data, train_ratio=0.8)
        
        tokenizer = GPT2Tokenizer.from_pretrained(CONFIG['model']['gpt2_model'])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.add_tokens(['[MASK]'])
        max_length = compute_max_length(train_data, tokenizer)
        CONFIG['model']['max_length'] = max_length
        CONFIG['evaluation']['max_length'] = max_length
        logger.info(f"Set dynamic max_length to {max_length}")
        
        logger.info("Starting training...")
        model = train_model(train_data, time_steps, CONFIG)
        
        logger.info("Evaluating on test set...")
        evaluate_model(test_data, time_steps, CONFIG)
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise

if __name__ == "__main__":
    main()