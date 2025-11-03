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
import json
from bert_score import score as bert_score
import math

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration dictionary (max_length will be set dynamically)
CONFIG = {
    'data': {
        'pkl_path': r'C:\Users\praveen solanki\Desktop\DL\eeg2text\DSLab\raw_eeg_data_10.pkl',
        # 'pkl_path': r'C:\Users\praveen solanki\Desktop\DL\eeg2text\DSLab/RAW_EEG_DATA_SINGLE_SENTENCE.pkl',
        'required_keys': ['word', 'eeg', 'sentence_idx', 'word_idx'],
    }, 
    'model': {
    'num_channels': 105,
    'd_model': 768,
    'num_heads': 8,
    'num_encoder_layers': 6,
    'gpt2_dim': 768,
    'max_length': None,  # Will be set dynamically
    'dropout': 0.1,
    'gpt2_model': 'gpt2',
    'gpt2': {
        'freeze_layers': 6
    }
},
    'training': {
        'epochs': 1,    
        'batch_size': 8,
        'learning_rate': 2e-5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': 'eeg_bert_finetuned.pt',
        'percentile' :80.00,
        'scheduler': {
            'warmup_steps': 100,  # Number of steps for warmup
            'total_steps': None   # Will be set dynamically based on epochs and dataloader
        },
        'k_folds': 2  # Number of folds for cross-validation
    },
    'evaluation': {
        'batch_size': 8,
        'max_length': None,  # Will be set dynamically
        'metrics': ['bleu', 'rouge1', 'rougeL', 'meteor', 'accuracy'],
        'temperature' : 0.5,
        'top_k' : 50,
        'top_p' : 0.95,
        'num_beams': 7,
        'additional_metrics': [ 'perplexity'], #'bert_score',
        'save_predictions': {
            'enable': True,
            'output_path': 'DeepSeek/predictions.json'
            }
    },
}

def setup_nltk():
    """Download required NLTK data."""
    try:
        nltk.download('wordnet', quiet=True)
        logger.info("NLTK WordNet downloaded successfully")
    except Exception as e:
        print("Failed to download NLTK WordNet")
        logger.error(f"Failed to download NLTK WordNet: {e}")
        raise

def compute_max_length(sentence_data: List[Dict], tokenizer, config : Dict, max_cap: int = 512, min_length: int = 10, percentile : float = None) -> int:
    """Compute dynamic max_length based on tokenized sentence lengths."""
    print("Computing max_length...")
    try:
        percentile = percentile if percentile is not None else config['training']['percentile']
        if not sentence_data:
            logger.warning("Empty sentence data. Using default max_length=50.")
            return 50
        
        token_lengths = []
        for s in sentence_data:
            text = s['text']
            tokens = tokenizer(text, truncation=True, max_length=max_cap)['input_ids']
            token_lengths.append(len(tokens))
            print(f"Processed {len(token_lengths)} sentences, sample lengths: {token_lengths[:5]}")
        
        if not token_lengths:
            logger.warning("No valid tokenized sentences. Using default max_length=50.")
            return 50
        
        # Use percentile to avoid outliers
        max_length = int(np.percentile(token_lengths, percentile))
        max_length = max(min_length, min(max_length, max_cap))
        print(f"Computed max_length: {max_length} at {percentile}th percentile")
        
        # Log statistics
        # logger.info(f"Token length statistics: min={min(token_lengths)}, max={max(token_lengths)}, "
        #             f"mean={np.mean(token_lengths):.2f}, {percentile}th percentile={max_length}")
        
        return max_length
    except Exception as e:
        logger.error(f"Error computing max_length: {e}. Using default max_length=50.")
        return 50

def normalize_eeg(eeg: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Normalize EEG data to target shape (num_words, channels, time_steps)."""
    print(f"Normalizing EEG with shape: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
    try:
        if not hasattr(eeg, 'shape'):
            raise ValueError("EEG data must be a numpy array")
        
        channels, time_steps = target_shape
        # Handle different input shapes
        if len(eeg.shape) == 2:
            print(f"EEG shape after initial processing: {eeg.shape}")
            eeg = eeg[np.newaxis, :, :]  # Add num_words dimension: (1, channels, time_steps)
        elif len(eeg.shape) == 3 and eeg[1]==105:  # (num_words, channels, time_steps)
            pass  # Already in correct shape
        else:
            raise ValueError(f"Unsupported EEG shape: {eeg.shape}")
        
        num_words, current_channels, current_time_steps = eeg.shape
        
        # Pad or truncate channels
        if current_channels < channels:
            eeg = np.pad(eeg, ((0, 0), (0, channels - current_channels), (0, 0)), mode='constant', constant_values=0)
        elif current_channels > channels:
            eeg = eeg[:, :channels, :]
        print(f"EEG shape after channel adjustment: {eeg.shape}")
        
        # Pad or truncate time_steps
        if current_time_steps < time_steps:
            eeg = np.pad(eeg, ((0, 0), (0, 0), (0, time_steps - current_time_steps)), mode='constant', constant_values=0)
        elif current_time_steps > time_steps:
            eeg = eeg[:, :, :time_steps]
        
        # print(f"Returning normalized EEG with shape: {eeg.shape}")
        logger.debug(f"Normalized EEG shape: {eeg.shape}")
        return eeg
    except Exception as e:
        logger.error(f"Error normalizing EEG data: {e}, shape: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
        raise



global global_eeg_df
global_eeg_df = None

def load_and_group_data(pkl_path: str, config: Dict) -> Tuple[List[Dict], int]:
    """Load pickle file and collect metadata for lazy loading, compute time_steps."""
    print(f"Loading metadata from {pkl_path}")
    try:
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"Pickle file not found at {pkl_path}")
        
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        df = pd.DataFrame(data)
        if not all(key in df.columns for key in config['data']['required_keys']):
            raise ValueError(f"Data missing required keys: {config['data']['required_keys']}")
        
        time_steps_list = []
        normalized_eegs = []

        for eeg in df['eeg']:
            eeg = eeg.T  # shape: (channels, time)
            if hasattr(eeg, 'shape') and len(eeg.shape) >= 2:
                eeg_mean = eeg.mean(axis=1, keepdims=True)
                eeg_std = eeg.std(axis=1, keepdims=True) + 1e-8  # to avoid div-by-zero
                normalized_eeg = (eeg - eeg_mean) / eeg_std
                # print(f"EEG stats - mean: {eeg.mean()}, std: {eeg.std()}, min: {eeg.min()}, max: {eeg.max()}")
                # print(f"Norm EEG stats - mean: {normalized_eeg.mean()}, std: {normalized_eeg.std()}, min: {normalized_eeg.min()}, max: {normalized_eeg.max()}")
                time_steps_list.append(normalized_eeg.shape[-1])
                normalized_eegs.append(normalized_eeg.T)  # convert back to (time, channels)
            else:
                logger.warning(f"Invalid EEG shape: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")
                normalized_eegs.append(eeg)

        df['eeg'] = normalized_eegs
    ####################################################################################
        if not time_steps_list:
            raise ValueError("No valid EEG data found to compute time_steps")
        
        time_steps = max(time_steps_list)
        logger.info(f"Detected time_steps values: {set(time_steps_list)}, using time_steps={time_steps}")
        
        sentences = df.groupby('sentence_idx')
        sentence_data = []
        
        for idx, group in sentences:
            sentence_data.append({
                'sentence_idx': idx,
                'words': group['word'].tolist(),
                'text': ' '.join(group['word'].tolist()),
                'eeg_indices': group.index.tolist()
            })
        
        if not sentence_data:
            raise ValueError("No valid sentence data processed")
        
        logger.info(f"Collected metadata for {len(sentence_data)} sentences")
        logger.debug(f"Sample metadata: {sentence_data[0]}")
        # print(f"Collected metadata for {len(sentence_data)} sentences")
        # print(f"Sample metadata: {sentence_data[0]}")
        
        global global_eeg_df
        global_eeg_df = df
        
        return sentence_data, time_steps
    except Exception as e:
        logger.error(f"Error in load_and_group_data: {e}")
        raise


def split_data(sentence_data: List[Dict], train_ratio: float = 0.8, test_ratio: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
    """Split sentence data into training and test sets."""
    try:
        if not sentence_data:
            raise ValueError("sentence_data is empty")
        if abs(train_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")
        
        train_data, test_data = train_test_split(
            sentence_data,
            test_size=test_ratio,
            random_state=42  # For reproducibility
        )
        
        logger.info(f"Split data: {len(train_data)} training and {len(test_data)} test sentences")
        return train_data, test_data
    except Exception as e:
        logger.error(f"Error in split_data: {e}")
        raise




class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return x
    



class EEGTextModel(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.d_model = config['model']['d_model']
        num_heads = config['model']['num_heads']
        num_layers = config['model']['num_encoder_layers']
        num_channels = config['model']['num_channels']
        
        self.projection = nn.Linear(num_channels, self.d_model)
        self.positional_encoding = PositionalEncoding(self.d_model, max_len=512)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=num_heads, 
            dim_feedforward=2048, 
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.gpt2 = GPT2LMHeadModel.from_pretrained(config['model']['gpt2_model'])
        self.tokenizer = GPT2Tokenizer.from_pretrained(config['model']['gpt2_model'])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def forward(self, eeg: torch.Tensor, text_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        # d_model = config['model']['d_model']
        batch_size, num_channels, num_words, time_steps = eeg.size()
        eeg_mean = eeg.mean(dim=3)  # (batch_size, num_channels, num_words)
        eeg_permuted = eeg_mean.permute(0, 2, 1)  # (batch_size, num_words, num_channels)
        projected = self.projection(eeg_permuted)  # (batch_size, num_words, d_model)
        encoded = self.positional_encoding(projected)
        encoded = encoded.permute(1, 0, 2)  # (num_words, batch_size, d_model)
        output = self.transformer_encoder(encoded)
        output = output.permute(1, 0, 2)  # (batch_size, num_words, d_model)
        
        gpt2_inputs = output
        max_length = self.config['model']['max_length']
        if gpt2_inputs.size(1) > max_length:
            gpt2_inputs = gpt2_inputs[:, :max_length, :]
        elif gpt2_inputs.size(1) < max_length:
            padding = torch.zeros(
                batch_size, max_length - gpt2_inputs.size(1), self.d_model,
                device=eeg.device
            )
            gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
        
        gpt2_outputs = self.gpt2(inputs_embeds=gpt2_inputs, labels=text_ids)
        return gpt2_outputs

    def generate_text(self, eeg: torch.Tensor, max_length: int, temperature: float = None, top_k: int = None, top_p: float = None, num_beams: int = None) -> List[str]:
        temperature = temperature if temperature is not None else self.config['evaluation']['temperature']
        top_k = top_k if top_k is not None else self.config['evaluation']['top_k']
        top_p = top_p if top_p is not None else self.config['evaluation']['top_p']
        num_beams = num_beams if num_beams is not None else self.config['evaluation']['num_beams']

        with torch.no_grad():
            batch_size, num_channels, num_words, time_steps = eeg.size()
            eeg_mean = eeg.mean(dim=3)  # (batch_size, num_channels, num_words)
            eeg_permuted = eeg_mean.permute(0, 2, 1)  # (batch_size, num_words, num_channels)
            projected = self.projection(eeg_permuted)  # (batch_size, num_words, d_model)
            encoded = self.positional_encoding(projected)
            encoded = encoded.permute(1, 0, 2)  # (num_words, batch_size, d_model)
            output = self.transformer_encoder(encoded)
            output = output.permute(1, 0, 2)  # (batch_size, num_words, d_model)
            
            gpt2_inputs = output
            attention_mask = (eeg.abs().sum(dim=(1, 3)) > 1e-6).float()
            if num_words > max_length:
                gpt2_inputs = gpt2_inputs[:, :max_length, :]
                attention_mask = attention_mask[:, :max_length]
            elif num_words < max_length:
                padding = torch.zeros(
                    batch_size, max_length - num_words, gpt2_inputs.size(2),
                    device=eeg.device
                )
                gpt2_inputs = torch.cat([gpt2_inputs, padding], dim=1)
                attention_mask = torch.cat([attention_mask, torch.zeros(batch_size, max_length - num_words, device=eeg.device)], dim=1)
            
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
                num_beams=num_beams,
                do_sample=True
            )
            texts = [self.tokenizer.decode(g, skip_special_tokens=True) for g in generated]
            return texts
        

class EEGTextDataset(Dataset):
    def __init__(self, sentence_data: List[Dict], tokenizer, config: Dict, time_steps: int):
        self.data = sentence_data
        self.tokenizer = tokenizer
        self.config = config
        self.time_steps = time_steps
        self.num_channels = config['model']['num_channels']
        print(f"EEGTextDataset initialized with {len(self.data)} samples")

    def __len__(self) -> int:
        return len(self.data)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            sentence = self.data[idx]
            eeg_indices = sentence['eeg_indices']
            text = sentence['text']
            
            eeg_list = []
            for eeg_idx in eeg_indices:
                eeg = global_eeg_df['eeg'].iloc[eeg_idx]
                # print(f'djfkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkf {eeg.shape}')
                eeg = eeg.T
                # print(f'djfkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkf {eeg.shape}')
                if eeg.shape[1] < self.time_steps:
                    pad = np.zeros((self.num_channels, self.time_steps - eeg.shape[1]))
                    eeg = np.concatenate([eeg, pad], axis=1)
                else:
                    eeg = eeg[:, :self.time_steps]
                eeg_list.append(eeg)
            
            sentence_eeg = np.stack(eeg_list, axis=0)
            sentence_eeg = np.transpose(sentence_eeg, (1, 0, 2))
            eeg_tensor = torch.tensor(sentence_eeg, dtype=torch.float32)
            
            text_tokens = self.tokenizer(
                text,
                return_tensors='pt',
                max_length=self.config['model']['max_length'],
                padding='max_length',
                truncation=True
            )
            
            print(f"Item {idx}: EEG shape={eeg_tensor.shape}, Text IDs shape={text_tokens['input_ids'].shape}")
            return eeg_tensor, text_tokens['input_ids'].squeeze()
        except Exception as e:
            logger.error(f"Dataset error at index {idx}: {e}")
            raise



def eeg_collate_fn(batch):
    print(f"Collating batch with {len(batch)} items")
    eegs, texts = zip(*batch)
    
    # Pad EEGs to max sentence length
    max_words = max(eeg.shape[1] for eeg in eegs)  # N dimension
    padded_eegs = []
    
    for eeg in eegs:
        # eeg shape: (C, N, T)
        C, N, T = eeg.shape
        if N < max_words:
            pad = torch.zeros((C, max_words - N, T))
            eeg = torch.cat([eeg, pad], dim=1)
        padded_eegs.append(eeg)
        print(f"Padded EEGs to max_words={max_words}, sample shape={padded_eegs[0].shape}")
    
    print(f"Returning batch: EEGs shape={torch.stack(padded_eegs).shape}, Texts shape={torch.stack(texts).shape}")
    return torch.stack(padded_eegs), torch.stack(texts)

def create_dataloader(sentence_data: List[Dict], tokenizer, config: Dict, time_steps: int, is_train: bool = True) -> DataLoader:
    """Create DataLoader for training or evaluation."""
    print(f"Creating DataLoader for {'training' if is_train else 'evaluation'}")
    if not sentence_data:
        raise ValueError("sentence_data is empty")
    if 'training' not in config or 'evaluation' not in config:
        raise ValueError("config missing 'training' or 'evaluation' keys")
    if not isinstance(time_steps, int) or time_steps <= 0:
        raise ValueError(f"Invalid time_steps: {time_steps}")
    if tokenizer is None:
        raise ValueError("Tokenizer is None")
    dataset = EEGTextDataset(sentence_data, tokenizer, config, time_steps)
    print(f"Dataset created with {len(dataset)} samples")
    batch_size = config['training']['batch_size'] if is_train else config['evaluation']['batch_size']
    shuffle = is_train
    print(f"DataLoader created: batch_size={batch_size}, shuffle={shuffle}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=eeg_collate_fn,
        num_workers=0
    )


from transformers import get_linear_schedule_with_warmup

def train_model(sentence_data: List[Dict], time_steps: int, config: Dict) -> EEGTextModel:
    """Train the EEG-to-Text model with learning rate scheduling."""
    print(f"Starting training: epochs={config['training']['epochs']}, batch_size={config['training']['batch_size']}, device={config['training']['device']}")
    try:
        model = EEGTextModel(config)
        model = model.to(config['training']['device'])
        tokenizer = model.tokenizer
        dataloader = create_dataloader(sentence_data, tokenizer, config, time_steps, is_train=True)
        print(f"DataLoader created with {len(dataloader)} batches")

        optimizer = AdamW(model.parameters(), lr=config['training']['learning_rate'])
        
        # Initialize learning rate scheduler
        total_steps = len(dataloader) * config['training']['epochs']
        config['training']['scheduler']['total_steps'] = total_steps  # Set dynamically
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config['training']['scheduler']['warmup_steps'],
            num_training_steps=total_steps
        )
        print(f"Learning rate scheduler initialized: warmup_steps={config['training']['scheduler']['warmup_steps']}, total_steps={total_steps}")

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
                scheduler.step()  # Update learning rate
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            current_lr = scheduler.get_last_lr()[0]
            logger.info(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Learning Rate: {current_lr:.6f}")
        
        torch.save(model.state_dict(), config['training']['model_save_path'])
        logger.info(f"Model saved to {config['training']['model_save_path']}")
        return model
    except Exception as e:
        logger.error(f"Error in train_model: {e}")
        raise


def compute_metrics(true_texts: List[str], pred_texts: List[str], config: Dict, model: Optional[nn.Module] = None) -> Dict:
    """Compute evaluation metrics including BLEU, ROUGE, METEOR, accuracy, BERTScore, and perplexity."""
    print(f"Computing metrics for {len(true_texts)} text pairs")
    try:
        bleu_scores = {f'bleu_{n}': [] for n in range(1, 5)}
        rouge_scores = []
        meteor_scores = []
        exact_matches = []
        bert_scores = []
        perplexities = []
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        for true, pred in zip(true_texts, pred_texts):
            if not pred.strip() or not true.strip():
                logger.warning(f"Skipping metrics for pair - True: '{true}', Pred: '{pred}'")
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
            
            # Compute additional metrics
            if 'bert_score' in config['evaluation']['additional_metrics']:
                P, R, F1 = bert_score([pred], [true], lang='en', model_type='roberta-large', verbose=False)
                bert_scores.append(F1.item())
            
            if 'perplexity' in config['evaluation']['additional_metrics'] and model is not None:
                model.eval()
                with torch.no_grad():
                    inputs = model.tokenizer(true, return_tensors='pt', truncation=True, max_length=config['evaluation']['max_length'])
                    input_ids = inputs['input_ids'].to(config['training']['device'])
                    outputs = model.gpt2(input_ids=input_ids, labels=input_ids)
                    perplexity = torch.exp(outputs.loss).item()
                    perplexities.append(perplexity)
        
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
        if bert_scores:
            metrics['bert_score'] = sum(bert_scores) / len(bert_scores)
        if perplexities:
            metrics['perplexity'] = sum(perplexities) / len(perplexities)
        
        return metrics
    except Exception as e:
        logger.error(f"Error in compute_metrics: {e}")
        raise



def evaluate_model(sentence_data: List[Dict], time_steps: int, config: Dict) -> None:
    """Evaluate the trained EEG-to-Text model."""
    print("Starting model evaluation...")
    try:
        model = EEGTextModel(config)
        model.load_state_dict(torch.load(config['training']['model_save_path'], map_location=config['training']['device']), strict=False)
        print(f"Model loaded from {config['training']['model_save_path']}")
        model = model.to(config['training']['device'])
        model.eval()
        
        dataloader = create_dataloader(sentence_data, model.tokenizer, config, time_steps, is_train=False)
        
        all_true_texts = []
        all_pred_texts = []
        
        for eeg, text_ids in tqdm(dataloader, desc="Evaluating"):
            eeg = eeg.to(config['training']['device'])
            true_texts = model.tokenizer.batch_decode(text_ids, skip_special_tokens=True)
            pred_texts = model.generate_text(
                eeg,
                max_length=config['evaluation']['max_length'],
                temperature=config['evaluation']['temperature'],
                top_k=config['evaluation']['top_k'],
                top_p=config['evaluation']['top_p'],
                num_beams =config['evaluation']['num_beams']
            )
            
            for true, pred in zip(true_texts, pred_texts):
                logger.info(f"True: {true}")
                logger.info(f"Pred: {pred}")
            
            all_true_texts.extend(true_texts)
            all_pred_texts.extend(pred_texts)
        
        if not all_true_texts:
            logger.warning("No valid predictions for evaluation.")
            return
        
        metrics = compute_metrics(all_true_texts, all_pred_texts, config, model=model)
        print(f"Evaluation metrics: {metrics}")
        for metric, value in metrics.items():
            logger.info(f"Average {metric.upper()}: {value:.4f}")
        
        # Save predictions to JSON if enabled
        if config['evaluation']['save_predictions']['enable']:
            output_path = config['evaluation']['save_predictions']['output_path']
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            predictions = [
                {"true_text": true, "pred_text": pred}
                for true, pred in zip(all_true_texts, all_pred_texts)
            ]
            try:
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(predictions, f, indent=4, ensure_ascii=False)
                logger.info(f"Predictions saved to {output_path}")
            except Exception as e:
                logger.error(f"Failed to save predictions to {output_path}: {e}")
    
    except Exception as e:
        logger.error(f"Error in evaluate_model: {e}")
        raise


from sklearn.model_selection import KFold
import numpy as np

def k_fold_cross_validation(sentence_data: List[Dict], time_steps: int, config: Dict) -> Dict:
    """Perform k-fold cross-validation and return aggregated metrics."""
    print(f"Starting {config['training']['k_folds']}-fold cross-validation...")
    try:
        k = config['training']['k_folds']
        kf = KFold(n_splits=k, shuffle=True, random_state=42)
        fold_metrics = []
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(sentence_data), 1):
            print(f"\nFold {fold}/{k}")
            logger.info(f"Starting fold {fold}/{k}")
            
            # Create train and test sets for this fold
            train_data = [sentence_data[i] for i in train_idx]
            test_data = [sentence_data[i] for i in test_idx]
            # print(f'jdddddddddddddddddk dffffffffffffffffffffffffffffffffffffffff{train_data}')
            logger.info(f"Fold {fold}: {len(train_data)} training samples, {len(test_data)} test samples")
            
            # Train model
            model = train_model(train_data, time_steps, config)
            
            # Evaluate model
            model.eval()
            dataloader = create_dataloader(test_data, model.tokenizer, config, time_steps, is_train=False)
            
            all_true_texts = []
            all_pred_texts = []
            
            for eeg, text_ids in tqdm(dataloader, desc=f"Fold {fold} Evaluation"):
                eeg = eeg.to(config['training']['device'])
                true_texts = model.tokenizer.batch_decode(text_ids, skip_special_tokens=True)
                pred_texts = model.generate_text(
                    eeg,
                    max_length=config['evaluation']['max_length'],
                    temperature=config['evaluation']['temperature'],
                    top_k=config['evaluation']['top_k'],
                    top_p=config['evaluation']['top_p'],
                    num_beams=config['evaluation']['num_beams']
                )
                all_true_texts.extend(true_texts)
                all_pred_texts.extend(pred_texts)
            
            if not all_true_texts:
                logger.warning(f"Fold {fold}: No valid predictions for evaluation.")
                continue
            
            # Compute metrics for this fold
            metrics = compute_metrics(all_true_texts, all_pred_texts, config, model=model)
            fold_metrics.append(metrics)
            print(f"Fold {fold} metrics: {metrics}")
            logger.info(f"Fold {fold} metrics: {metrics}")
            
            # Save predictions for this fold
            if config['evaluation']['save_predictions']['enable']:
                output_path = f"{config['evaluation']['save_predictions']['output_path']}_fold_{fold}.json"
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                predictions = [
                    {"true_text": true, "pred_text": pred}
                    for true, pred in zip(all_true_texts, all_pred_texts)
                ]
                try:
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(predictions, f, indent=4, ensure_ascii=False)
                    logger.info(f"Fold {fold} predictions saved to {output_path}")
                except Exception as e:
                    logger.error(f"Fold {fold}: Failed to save predictions to {output_path}: {e}")
        
        all_metrics = set()
        for fm in fold_metrics:
            all_metrics.update(fm.keys())

        aggregated_metrics = {}
        for metric in all_metrics:
            values = [fm.get(metric, None) for fm in fold_metrics]
            valid_values = [v for v in values if v is not None]
            if valid_values:
                aggregated_metrics[metric] = {
                    'mean': np.mean(valid_values),
                    'std': np.std(valid_values)
                }
            else:
                logger.warning(f"No values for metric '{metric}'")
        
        print("\nCross-Validation Results:")
        for metric, stats in aggregated_metrics.items():
            print(f"{metric.upper()}: Mean={stats['mean']:.4f}, Std={stats['std']:.4f}")
            logger.info(f"Average {metric.upper()}: Mean={stats['mean']:.4f}, Std={stats['std']:.4f}")
        
        return aggregated_metrics
    except Exception as e:
        logger.error(f"Error in k_fold_cross_validation: {e}")
        raise



def main():
    """Main function to run the EEG-to-Text pipeline with k-fold cross-validation."""
    print("Starting EEG-to-Text pipeline...")
    try:
        setup_nltk()
        sentence_data, time_steps = load_and_group_data(CONFIG['data']['pkl_path'], CONFIG)
        logger.info(f"Processed {len(sentence_data)} sentences with time_steps={time_steps}")
        logger.debug(f"Sample data: {sentence_data[0]}")
        
        # Compute dynamic max_length
        tokenizer = GPT2Tokenizer.from_pretrained(CONFIG['model']['gpt2_model'])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        max_length = compute_max_length(sentence_data, tokenizer, CONFIG)
        CONFIG['model']['max_length'] = max_length
        CONFIG['evaluation']['max_length'] = max_length
        logger.info(f"Set dynamic max_length to {max_length}")
        
        # Perform k-fold cross-validation
        logger.info("Starting k-fold cross-validation...")
        metrics = k_fold_cross_validation(sentence_data, time_steps, CONFIG)
        print("Cross-validation completed")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    main()