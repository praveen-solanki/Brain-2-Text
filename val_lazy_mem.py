from datetime import datetime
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

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration dictionary (max_length will be set dynamically)
CONFIG = {
    'data': {
        'pkl_path': 'DSLab/raw_eeg_data_10.pkl',
        'required_keys': ['word', 'eeg', 'sentence_idx', 'word_idx'],
    },
    'model': {
        'num_channels': 105,
        'cnn_output_dim': 768,
        'bert_hidden_dim': 768,
        'gpt2_dim': 768,
        'max_length': None,  # Will be set dynamically
        'dropout': 0.2,
        'dropout_cnn' : 0.2,
        'num_heads': 12,
        'bert_model': 'bert-base-uncased',
        'gpt2_model': 'gpt2',
        'num_attention_layers': 1,
        'bert': {
            'freeze_layers': 9  # Freeze first 6 layers of BERT (out of 12)
        },
        'gpt2': {
            'freeze_layers': 6  # Freeze first 6 layers of GPT-2 (out of 12)
        }
    },
    'training': {
        'epochs': 1,
        'batch_size': 4,
        'train_ratio': 0.7,
        'val_ratio': 0.2,
        'test_ratio': 0.1,
        'learning_rate': 1e-5,
        'learning_rate_bert': 2e-5,
        'learning_rate_gpt2': 1e-5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': 'dataset/eeg_bert_finetuned.pt',
        'loss_log_path' : 'dataset/loss_log.txt',
        'percentile': 100.00,
    },
    'evaluation': {
        'batch_size': 4,
        'max_length': None,  # Will be set dynamically
        'metrics': ['bleu', 'rouge1', 'rougeL', 'meteor', 'accuracy'],
        'temperature': 0.7,
        'top_k': 40,
        'top_p': 0.8,
        'num_beams': 8,
        'additional_metrics': ['perplexity'],
        'save_predictions': {
            'enable': True,
            'output_path': 'dataset/predictions.json'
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

def compute_max_length(sentence_data: List[Dict], tokenizer, config: Dict, max_cap: int = 512, min_length: int = 10, percentile: float = None) -> int:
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
            # print(f"Processed {len(token_lengths)} sentences, sample lengths: {token_lengths[:5]}")

        if not token_lengths:
            logger.warning("No valid tokenized sentences. Using default max_length=50.")
            return 50

        max_length = int(np.percentile(token_lengths, percentile))
        max_length = max(min_length, min(max_length, max_cap))
        print(f"Computed max_length: {max_length} at {percentile}th percentile")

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
        if len(eeg.shape) == 2:
            print(f"EEG shape after initial processing: {eeg.shape}")
            eeg = eeg[np.newaxis, :, :]  # Add num_words dimension: (1, channels, time_steps)
        elif len(eeg.shape) == 3 and eeg.shape[1] == 105:  # (num_words, channels, time_steps)
            pass  # Already in correct shape
        else:
            raise ValueError(f"Unsupported EEG shape: {eeg.shape}")

        num_words, current_channels, current_time_steps = eeg.shape

        if current_channels < channels:
            eeg = np.pad(eeg, ((0, 0), (0, channels - current_channels), (0, 0)), mode='constant', constant_values=0)
        elif current_channels > channels:
            eeg = eeg[:, :channels, :]
        print(f"EEG shape after channel adjustment: {eeg.shape}")

        if current_time_steps < time_steps:
            eeg = np.pad(eeg, ((0, 0), (0, 0), (0, time_steps - current_time_steps)), mode='constant', constant_values=0)
        elif current_time_steps > time_steps:
            eeg = eeg[:, :, :time_steps]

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
        for eeg in df['eeg']:
            eeg = eeg.T
            if hasattr(eeg, 'shape') and len(eeg.shape) >= 2:
                time_steps_list.append(eeg.shape[-1])
            else:
                logger.warning(f"Invalid EEG shape: {eeg.shape if hasattr(eeg, 'shape') else 'N/A'}")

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

        global global_eeg_df
        global_eeg_df = df

        return sentence_data, time_steps
    except Exception as e:
        logger.error(f"Error in load_and_group_data: {e}")
        raise

def split_data(sentence_data: List[Dict], train_ratio: float = 0.7, val_ratio: float = 0.1, test_ratio: float = 0.2) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split sentence data into training, validation, and test sets."""
    try:
        if not sentence_data:
            raise ValueError("sentence_data is empty")
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")
        
        # First split: train + val vs test
        train_val_data, test_data = train_test_split(
            sentence_data,
            test_size=test_ratio,
            random_state=42
        )
        
        # Second split: train vs val
        train_ratio_adj = train_ratio / (train_ratio + val_ratio)
        train_data, val_data = train_test_split(
            train_val_data,
            train_size=train_ratio_adj,
            random_state=42
        )
        
        logger.info(f"Split data: {len(train_data)} training, {len(val_data)} validation, {len(test_data)} test sentences")
        return train_data, val_data, test_data
    except Exception as e:
        logger.error(f"Error in split_data: {e}")
        raise
        
class DynamicEEGConv(nn.Module):
    """Sentence-processing CNN with 2D operations"""
    def __init__(self, config: Dict,num_channels: int, output_dim: int, time_steps: int):
        super().__init__()
        self.time_steps = time_steps

        self.conv1 = nn.Conv2d(1, 8, kernel_size=(1, 32), padding=(0, 16))
        self.bn1 = nn.BatchNorm2d(8)
        self.depthwise = nn.Conv2d(
            8, 8*16,
            kernel_size=(num_channels, 1),
            groups=8
        )
        self.bn2 = nn.BatchNorm2d(128)
        self.elu1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 8))
        self.drop1 = nn.Dropout(config['model']['dropout_cnn'])  # Reduced from 0.5

        self.conv2 = nn.Conv2d(128, 16, kernel_size=(1, 16), padding=(0, 8))
        self.bn3 = nn.BatchNorm2d(16)
        self.elu2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(config['model']['dropout_cnn'])  # Reduced from 0.5

        with torch.no_grad():
            dummy = torch.randn(1, 1, num_channels, time_steps)
            dummy = self._forward_features(dummy)
            self.flatten_size = dummy.shape[1]
            print(f"DynamicEEGConv initialized, flatten_size: {self.flatten_size}")

        self.fc = nn.Linear(self.flatten_size, output_dim)

    def _forward_features(self, x):
        """Extract features from the input without applying the final linear layer"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = self.elu1(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.conv2(x)
        x = self.bn3(x)
        x = self.elu2(x)
        x = self.pool2(x)
        x = self.drop2(x)

        return x.view(x.size(0), -1)  # Flatten the features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Complete forward pass including the final linear layer"""
        features = self._forward_features(x)
        return self.fc(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Public method to access features directly if needed"""
        return self._forward_features(x)

class EEGTextModel(nn.Module):
    """EEG-to-Text model combining CNN, BERT, and GPT-2."""
    def __init__(self, config: Dict, time_steps: int):
        super().__init__()
        self.config = config
        self.time_steps = time_steps
        self.cnn = DynamicEEGConv(
            self.config,
            num_channels=config['model']['num_channels'],
            output_dim=config['model']['cnn_output_dim'],
            time_steps=time_steps
        )
        print("Initialized DynamicEEGConv")

        self.bert = BertModel.from_pretrained(config['model']['bert_model'])
        bert_freeze_layers = config['model']['bert'].get('freeze_layers', 0)
        if bert_freeze_layers > 0:
            for name, param in self.bert.named_parameters():
                if 'embeddings' in name or any(f'layer.{i}.' in name for i in range(bert_freeze_layers)):
                    param.requires_grad = False
            logger.info(f"Froze first {bert_freeze_layers} layers of BERT")
        print("Initialized BERT model")

        self.dropout = nn.Dropout(config['model']['dropout'])
        num_attention_layers = config['model'].get('num_attention_layers', 1)
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=config['model']['bert_hidden_dim'],
                num_heads=config['model']['num_heads'],
                dropout=config['model']['dropout']
            ) for _ in range(num_attention_layers)
        ])
        print(f"Initialized {num_attention_layers} MultiheadAttention layers")

        self.gpt2 = GPT2LMHeadModel.from_pretrained(config['model']['gpt2_model'])
        gpt2_freeze_layers = config['model']['gpt2'].get('freeze_layers', 0)
        if gpt2_freeze_layers > 0:
            for name, param in self.gpt2.named_parameters():
                if 'wte' in name or 'wpe' in name or any(f'h.{i}.' in name for i in range(gpt2_freeze_layers)):
                    param.requires_grad = False
            logger.info(f"Froze first {gpt2_freeze_layers} layers of GPT-2")
        print("Initialized GPT-2 model")

        self.tokenizer = GPT2Tokenizer.from_pretrained(config['model']['gpt2_model'])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.layer_norm = nn.LayerNorm(config['model']['bert_hidden_dim'])

    def forward(self, eeg: torch.Tensor, text_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        try:
            batch_size, _, num_words, _ = eeg.size()
            eeg_processed = eeg.permute(0, 2, 1, 3)
            eeg_processed = eeg_processed.reshape(-1, 1, self.config['model']['num_channels'], self.time_steps)
            cnn_features = self.cnn(eeg_processed)
            cnn_features = cnn_features.view(batch_size, num_words, -1)
            #print(f"After CNN: cnn_features shape={cnn_features.shape}")

            bert_inputs = self.dropout(cnn_features)
            bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
            bert_outputs = bert_outputs.permute(1, 0, 2)
            #print(f"After BERT: bert_outputs shape={bert_outputs.shape}")

            attn_mask = (eeg.sum(dim=(1, 3)) != 0).float()

            attn_output = bert_outputs
            for i, attention in enumerate(self.attention_layers):
                attn_output, _ = attention(
                    attn_output,
                    attn_output,
                    attn_output,
                    key_padding_mask=(1 - attn_mask).bool()
                )
                attn_output = self.layer_norm(attn_output)
                #print(f"After attention layer {i+1}: attn_output shape={attn_output.shape}")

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
            #print(f"After GPT-2: gpt2_outputs shape={gpt2_outputs.logits.shape if hasattr(gpt2_outputs, 'logits') else 'N/A'}")
            return gpt2_outputs
        except Exception as e:
            logger.error(f"Error in EEGTextModel forward: {e}, EEG shape: {eeg.shape}, Text_ids shape: {text_ids.shape if text_ids is not None else 'None'}")
            raise

    def generate_text(self, eeg: torch.Tensor, max_length: int, temperature: float = None, top_k: int = None, top_p: float = None, num_beams: int = None) -> List[str]:
        try:
            temperature = temperature if temperature is not None else self.config['evaluation']['temperature']
            top_k = top_k if top_k is not None else self.config['evaluation']['top_k']
            top_p = top_p if top_p is not None else self.config['evaluation']['top_p']
            num_beams = num_beams if num_beams is not None else self.config['evaluation']['num_beams']

            if len(eeg.shape) != 4:
                logger.error(f"Expected 4D EEG tensor (batch_size, channels, num_words, time_steps), got shape {eeg.shape}")
                raise ValueError(f"Invalid EEG shape: {eeg.shape}")
            logger.debug(f"Input EEG shape: {eeg.shape}")

            with torch.no_grad():
                batch_size, _, num_words, _ = eeg.size()
                eeg_processed = eeg.permute(0, 2, 1, 3)
                eeg_processed = eeg_processed.reshape(-1, 1,
                                                    self.config['model']['num_channels'],
                                                    self.time_steps)
                cnn_features = self.cnn(eeg_processed)
                cnn_features = cnn_features.view(batch_size, num_words, -1)
                #print(f"Generate text - CNN features shape: {cnn_features.shape}")

                attn_mask = (eeg.abs().sum(dim=(1, 3)) > 1e-6).float()
                bert_inputs = self.dropout(cnn_features)
                bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
                bert_outputs = bert_outputs.permute(1, 0, 2)
                #print(f"Generate text - BERT outputs shape: {bert_outputs.shape}")

                attn_output = bert_outputs
                for i, attention in enumerate(self.attention_layers):
                    attn_output, _ = attention(
                        attn_output,
                        attn_output,
                        attn_output,
                        key_padding_mask=(1 - attn_mask).bool()
                    )
                    attn_output = self.layer_norm(attn_output)
                    # print(f"Generate text - Attention layer {i+1} output shape: {attn_output.shape}")

                gpt2_inputs = attn_output.permute(1, 0, 2).to(eeg.device)
                logger.debug(f"GPT-2 inputs shape: {gpt2_inputs.shape}")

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
                logger.debug(f"GPT-2 attention mask shape: {attention_mask.shape}")

                if self.tokenizer.pad_token_id is None:
                    self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                    logger.warning("pad_token_id not set, using eos_token_id")

                max_new_tokens = max_length
                #print(f"GPT-2 inputs mean: {gpt2_inputs.mean()}, std: {gpt2_inputs.std()}")
                generated = self.gpt2.generate(
                    inputs_embeds=gpt2_inputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    num_beams=num_beams,
                    do_sample=True
                )
                # print(f"Raw generated token IDs: {generated}")
                generated = generated.view(batch_size, -1) if generated.dim() == 2 else generated
                texts = [self.tokenizer.decode(g, skip_special_tokens=True) for g in generated]
                logger.debug(f"Generated texts: {texts}")
                # print(f"Generated texts: {texts[:]}")
                return texts
        except Exception as e:
            logger.error(f"Error in generate_text: {e}, EEG shape: {eeg.shape}")
            raise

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
                eeg = eeg.T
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

            #print(f"Item {idx}: EEG shape={eeg_tensor.shape}, Text IDs shape={text_tokens['input_ids'].shape}")
            return eeg_tensor, text_tokens['input_ids'].squeeze()
        except Exception as e:
            logger.error(f"Dataset error at index {idx}: {e}")
            raise

def eeg_collate_fn(batch):
    #print(f"Collating batch with {len(batch)} items")
    eegs, texts = zip(*batch)

    max_words = max(eeg.shape[1] for eeg in eegs)
    padded_eegs = []

    for eeg in eegs:
        C, N, T = eeg.shape
        if N < max_words:
            pad = torch.zeros((C, max_words - N, T))
            eeg = torch.cat([eeg, pad], dim=1)
        padded_eegs.append(eeg)
        #print(f"Padded EEGs to max_words={max_words}, sample shape={padded_eegs[0].shape}")

    #print(f"Returning batch: EEGs shape={torch.stack(padded_eegs).shape}, Texts shape={torch.stack(texts).shape}")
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

def train_model(sentence_data: List[Dict], val_data: List[Dict], time_steps: int, config: Dict) -> EEGTextModel:
    """Train the EEG-to-Text model with learning rate scheduling and validation."""
    print(f"Starting training: epochs={config['training']['epochs']}, batch_size={config['training']['batch_size']}, device={config['training']['device']}")
    try:
        log_path = config['training']['loss_log_path']
        model = EEGTextModel(config, time_steps)
        model = model.to(config['training']['device'])
        tokenizer = model.tokenizer
        
        # Create DataLoaders for training and validation
        train_dataloader = create_dataloader(sentence_data, tokenizer, config, time_steps, is_train=True)
        val_dataloader = create_dataloader(val_data, tokenizer, config, time_steps, is_train=False)
        print(f"Train DataLoader created with {len(train_dataloader)} batches")
        print(f"Validation DataLoader created with {len(val_dataloader)} batches")

        # Optimizer
        cnn_params = list(model.cnn.parameters())
        bert_params = list(model.bert.parameters())
        gpt2_params = list(model.gpt2.parameters())
        optimizer = AdamW([
            {'params': cnn_params, 'lr': config['training']['learning_rate']},
            {'params': bert_params, 'lr': config['training']['learning_rate_bert']},
            {'params': gpt2_params, 'lr': config['training']['learning_rate_gpt2']}
        ])

        model.train()
        
        for epoch in range(config['training']['epochs']):
            # Training
            total_train_loss = 0
            for eeg, text_ids in tqdm(train_dataloader, desc=f"Epoch {epoch+1} (Training)"):
                eeg, text_ids = eeg.to(config['training']['device']), text_ids.to(config['training']['device'])
                optimizer.zero_grad()
                outputs = model(eeg, text_ids)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()
            
            avg_train_loss = total_train_loss / len(train_dataloader)
            
            # Validation
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for eeg, text_ids in tqdm(val_dataloader, desc=f"Epoch {epoch+1} (Validation)"):
                    eeg, text_ids = eeg.to(config['training']['device']), text_ids.to(config['training']['device'])
                    outputs = model(eeg, text_ids)
                    loss = outputs.loss
                    total_val_loss += loss.item()
            
            avg_val_loss = total_val_loss / len(val_dataloader)
            model.train()
            
            # Log both training and validation loss
            logger.info(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}")
            with open(log_path, 'a') as f:  # Use append mode
                f.write(f"Timestamp: {datetime.now()}\n")
                f.write(f"Epoch {epoch+1}/{config['training']['epochs']}\n")
                f.write(f"Average Train Loss: {avg_train_loss:.4f}\n")
                f.write(f"Average Validation Loss: {avg_val_loss:.4f}\n")
                f.write("-" * 50 + "\n")
        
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
        model = EEGTextModel(config, time_steps)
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
                num_beams=config['evaluation']['num_beams']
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

def main():
    """Main function to run the EEG-to-Text pipeline with train-val-test split."""
    print("Starting EEG-to-Text pipeline...")
    try:
        setup_nltk()
        sentence_data, time_steps = load_and_group_data(CONFIG['data']['pkl_path'], CONFIG)
        logger.info(f"Processed {len(sentence_data)} sentences with time_steps={time_steps}")
        logger.debug(f"Sample data: {sentence_data[0]}")
        
        tokenizer = GPT2Tokenizer.from_pretrained(CONFIG['model']['gpt2_model'])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        max_length = compute_max_length(sentence_data, tokenizer, CONFIG)
        CONFIG['model']['max_length'] = max_length
        CONFIG['evaluation']['max_length'] = max_length
        logger.info(f"Set dynamic max_length to {max_length}")
        
        # Split data into train, validation, and test
        train_data, val_data, test_data = split_data(
            sentence_data,
            train_ratio=CONFIG['training']['train_ratio'],
            val_ratio=CONFIG['training']['val_ratio'],
            test_ratio=CONFIG['training']['test_ratio']
        )
        logger.info(f"Data split: {len(train_data)} training, {len(val_data)} validation, {len(test_data)} test samples")
        
        # Train model with validation
        model = train_model(train_data, val_data, time_steps, CONFIG)
        
        logger.info("Evaluating model on test set...")
        evaluate_model(test_data, time_steps, CONFIG)
        print("Evaluation completed")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    main()