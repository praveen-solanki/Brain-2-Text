import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertModel, GPT2LMHeadModel, GPT2TokenizerFast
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
        'pkl_path': r'C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_40_percent_last.pkl',
        'required_keys': ['word', 'eeg', 'sentence_idx', 'word_idx'],
    },
    'model': {
        'num_channels': 105,
        'cnn_output_dim': 768,
        'bert_hidden_dim': 768,
        'gpt2_dim': 768,
        'max_length': None,  # Set dynamically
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
        'epochs': 1,
        'batch_size': 8,
        'learning_rate': 2e-5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': 'eeg_bert_finetuned.pt',
    },
    'evaluation': {
        'batch_size': 8,
        'max_length': None,  # Set dynamically
        'metrics': ['bleu', 'rouge1', 'rougeL', 'meteor', 'accuracy'],
    },
}

def setup_nltk():
    """Download required NLTK data."""
    nltk.download('wordnet', quiet=True)
    logger.info("NLTK WordNet downloaded successfully")

def compute_max_length(sentence_data: List[Dict], tokenizer, max_cap: int = 512, min_length: int = 10, percentile: float = 100.0) -> int:
    """Compute dynamic max_length based on tokenized sentence lengths."""
    token_lengths = [len(tokenizer(s['text'], truncation=True, max_length=max_cap)['input_ids']) for s in sentence_data]
    max_length = int(np.percentile(token_lengths, percentile)) if token_lengths else 50
    max_length = max(min_length, min(max_length, max_cap))
    logger.info(f"Set max_length to {max_length}")
    return max_length

def normalize_eeg(eeg: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Normalize EEG data to target shape."""
    channels, time_steps = target_shape
    if len(eeg.shape) == 2:
        eeg = eeg[np.newaxis, :, :]  # Add num_words dimension
    elif len(eeg.shape) != 3:
        raise ValueError(f"Unsupported EEG shape: {eeg.shape}")
    
    num_words, current_channels, current_time_steps = eeg.shape
    if current_channels != channels or current_time_steps != time_steps:
        eeg_padded = np.zeros((num_words, channels, time_steps), dtype=eeg.dtype)
        min_channels = min(current_channels, channels)
        min_time_steps = min(current_time_steps, time_steps)
        eeg_padded[:, :min_channels, :min_time_steps] = eeg[:, :min_channels, :min_time_steps]
        eeg = eeg_padded
    return eeg

def load_and_group_data(pkl_path: str, config: Dict) -> Tuple[List[Dict], int]:
    """Load and group EEG data by sentence."""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    df = pd.DataFrame(data)
    if not all(key in df.columns for key in config['data']['required_keys']):
        raise ValueError(f"Data missing required keys: {config['data']['required_keys']}")
    
    time_steps = max(eeg.shape[-1] for eeg in df['eeg'] if hasattr(eeg, 'shape') and len(eeg.shape) >= 2)
    sentence_data = []
    for idx, group in df.groupby('sentence_idx'):
        eeg_list = [normalize_eeg(eeg.T, (config['model']['num_channels'], time_steps)) for eeg in group['eeg'].values]
        if not eeg_list:
            continue
        eeg_data = np.concatenate(eeg_list, axis=0) if len(eeg_list) > 1 else eeg_list[0]
        if len(eeg_data.shape) == 2:
            eeg_data = eeg_data[np.newaxis, :, :]
        sentence_data.append({'eeg': eeg_data, 'text': ' '.join(group['word'].tolist())})
    logger.info(f"Processed {len(sentence_data)} sentences with time_steps={time_steps}")
    return sentence_data, time_steps


def split_data(sentence_data: List[Dict], train_ratio: float = 0.8) -> Tuple[List[Dict], List[Dict]]:
    """Split data into training and test sets."""
    train_data, test_data = train_test_split(sentence_data, train_size=train_ratio, random_state=42)
    logger.info(f"Split: {len(train_data)} train, {len(test_data)} test")
    return train_data, test_data

class DynamicEEGConv(nn.Module):
    """Dynamic CNN for EEG processing."""
    def __init__(self, num_channels: int, output_dim: int, time_steps: int, layer_configs: List[Dict], pool_kernel_size: int, pool_stride: int):
        super().__init__()
        self.layers = nn.ModuleList()
        in_channels = num_channels
        for cfg in layer_configs:
            conv = nn.Conv1d(in_channels, cfg['out_channels'], cfg['kernel_size'], stride=cfg.get('stride', 1),
                             padding=cfg.get('padding', 0), dilation=cfg.get('dilation', 1))
            self.layers.extend([conv, nn.BatchNorm1d(cfg['out_channels']), nn.ReLU(), nn.Dropout(0.1), nn.MaxPool1d(pool_kernel_size, pool_stride)])
            in_channels = cfg['out_channels']
        
        size = time_steps
        for cfg in layer_configs:
            size = (size + 2 * cfg.get('padding', 0) - cfg.get('dilation', 1) * (cfg['kernel_size'] - 1) - 1) // cfg.get('stride', 1) + 1
            size = size // pool_stride
        if size <= 0:
            raise ValueError("Negative or zero output size from CNN layers")
        self.fc = nn.Linear(in_channels * size, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class EEGTextModel(nn.Module):
    """EEG-to-Text model with CNN, BERT, and GPT-2, including MLM for fine-tuning."""
    def __init__(self, config: Dict, time_steps: int):
        super().__init__()
        self.config = config
        self.time_steps = time_steps
        self.cnn = DynamicEEGConv(
            config['model']['num_channels'], config['model']['cnn_output_dim'], time_steps,
            config['model']['cnn_layers'], config['model']['pool_kernel_size'], config['model']['pool_stride']
        )
        self.bert = BertModel.from_pretrained(config['model']['bert_model'])
        self.dropout = nn.Dropout(config['model']['dropout'])
        self.mlm_head = nn.Linear(config['model']['bert_hidden_dim'], len(GPT2TokenizerFast.from_pretrained(config['model']['gpt2_model'])))
        self.attention = nn.MultiheadAttention(config['model']['bert_hidden_dim'], config['model']['num_heads'], dropout=config['model']['dropout'])
        self.layer_norm = nn.LayerNorm(config['model']['bert_hidden_dim'])
        self.gpt2 = GPT2LMHeadModel.from_pretrained(config['model']['gpt2_model'])
        self.tokenizer = GPT2TokenizerFast.from_pretrained(config['model']['gpt2_model'])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.mask_token_id = self.tokenizer.convert_tokens_to_ids('[MASK]') if '[MASK]' in self.tokenizer.vocab else self.tokenizer.unk_token_id

    def forward(self, eeg: torch.Tensor, input_ids: torch.Tensor, mlm_labels: torch.Tensor, attention_mask: torch.Tensor) -> Dict:
        batch_size, num_tokens = eeg.size(0), eeg.size(1)
        eeg = eeg.view(-1, eeg.size(2), eeg.size(3))
        cnn_features = self.cnn(eeg).view(batch_size, num_tokens, -1)
        
        bert_inputs = self.dropout(cnn_features)
        bert_outputs = self.bert(inputs_embeds=bert_inputs, attention_mask=attention_mask).last_hidden_state
        
        mlm_logits = self.mlm_head(bert_outputs)
        mlm_loss = F.cross_entropy(mlm_logits.view(-1, len(self.tokenizer)), mlm_labels.view(-1), ignore_index=-100)
        
        bert_outputs = bert_outputs.permute(1, 0, 2)
        attn_output, _ = self.attention(bert_outputs, bert_outputs, bert_outputs, key_padding_mask=(1 - attention_mask).bool())
        attn_output = self.layer_norm(attn_output)
        gpt2_inputs = attn_output.permute(1, 0, 2)
        
        if gpt2_inputs.size(1) != self.config['model']['max_length']:
            gpt2_inputs = F.pad(gpt2_inputs, (0, 0, 0, self.config['model']['max_length'] - gpt2_inputs.size(1)))
        
        gpt2_outputs = self.gpt2(inputs_embeds=gpt2_inputs, labels=input_ids, attention_mask=attention_mask)
        total_loss = mlm_loss + gpt2_outputs.loss
        return {'loss': total_loss, 'mlm_loss': mlm_loss, 'lm_loss': gpt2_outputs.loss}

    def generate_text(self, eeg: torch.Tensor, max_length: int, temperature: float = 1.0, top_k: int = None, top_p: float = None) -> List[str]:
        with torch.no_grad():
            batch_size, num_tokens = eeg.size(0), eeg.size(1)
            eeg = eeg.view(-1, eeg.size(2), eeg.size(3))
            cnn_features = self.cnn(eeg).view(batch_size, num_tokens, -1)
            bert_inputs = self.dropout(cnn_features)
            bert_outputs = self.bert(inputs_embeds=bert_inputs).last_hidden_state
            bert_outputs = bert_outputs.permute(1, 0, 2)
            attn_mask = torch.ones(batch_size, num_tokens, device=eeg.device)
            attn_output, _ = self.attention(bert_outputs, bert_outputs, bert_outputs, key_padding_mask=(1 - attn_mask).bool())
            attn_output = self.layer_norm(attn_output)
            gpt2_inputs = attn_output.permute(1, 0, 2)
            
            if gpt2_inputs.size(1) < max_length:
                gpt2_inputs = F.pad(gpt2_inputs, (0, 0, 0, max_length - gpt2_inputs.size(1)))
            elif gpt2_inputs.size(1) > max_length:
                gpt2_inputs = gpt2_inputs[:, :max_length, :]
            attention_mask = torch.ones(batch_size, max_length, device=eeg.device)
            
            generated = self.gpt2.generate(
                inputs_embeds=gpt2_inputs, attention_mask=attention_mask, max_new_tokens=max_length,
                temperature=temperature, top_k=top_k, top_p=top_p, do_sample=True, pad_token_id=self.tokenizer.pad_token_id
            )
            return [self.tokenizer.decode(g, skip_special_tokens=True) for g in generated]

class EEGTextDataset(Dataset):
    """Dataset with token-level EEG mapping, masking, and augmentation."""
    def __init__(self, sentence_data: List[Dict], tokenizer, config: Dict, time_steps: int, is_train: bool = True):
        self.data = sentence_data
        self.tokenizer = tokenizer
        self.config = config
        self.time_steps = time_steps
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eeg = self.data[idx]['eeg']
        text = self.data[idx]['text']
        encoded = self.tokenizer(text, return_tensors='pt', max_length=self.config['model']['max_length'],
                                 padding='max_length', truncation=True, return_special_tokens_mask=True, return_attention_mask=True)
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        word_ids = encoded.word_ids()
        
        # Ensure word_ids are within valid EEG index range
        max_eeg_index = eeg.shape[0] - 1
        eeg_per_token = []
        for i in range(len(input_ids)):
            word_idx = word_ids[i]
            if word_idx is not None and 0 <= word_idx <= max_eeg_index:
                eeg_per_token.append(eeg[word_idx])
            else:
                eeg_per_token.append(np.zeros((eeg.shape[1], eeg.shape[2]), dtype=eeg.dtype))
                if word_idx is not None:
                    logger.debug(f"Out-of-bounds word_idx {word_idx} at token {i} for sentence: {text}")
        eeg_per_token = np.stack(eeg_per_token, axis=0)
        
        if self.is_train:
            logger.info(f"Data size before augmentation for sentence {idx}: {eeg_per_token.shape}")
    
            if random.random() < 0.5:
                eeg_per_token += np.random.normal(0, 0.01, eeg_per_token.shape)
                logger.info(f"Data size after augmentation for sentence {idx}: {eeg_per_token.shape}")

            mask_prob = 0.15
            masked_indices = torch.bernoulli(torch.full(input_ids.shape, mask_prob)).bool()
            special_tokens_mask = encoded['special_tokens_mask'].squeeze(0).bool()
            masked_indices = masked_indices & ~special_tokens_mask
            mlm_labels = input_ids.clone()
            mlm_labels[~masked_indices] = -100
            mask_token_id = self.tokenizer.convert_tokens_to_ids('[MASK]') if '[MASK]' in self.tokenizer.vocab else self.tokenizer.unk_token_id
            input_ids[masked_indices] = mask_token_id
        else:
            mlm_labels = torch.full_like(input_ids, -100)
        
        return (torch.tensor(eeg_per_token, dtype=torch.float32), input_ids, mlm_labels, attention_mask)

def eeg_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for batching."""
    eeg, input_ids, mlm_labels, attention_mask = zip(*batch)
    return (torch.stack(eeg), torch.stack(input_ids), torch.stack(mlm_labels), torch.stack(attention_mask))

def create_dataloader(sentence_data: List[Dict], tokenizer, config: Dict, time_steps: int, is_train: bool = True) -> DataLoader:
    """Create DataLoader."""
    dataset = EEGTextDataset(sentence_data, tokenizer, config, time_steps, is_train)
    batch_size = config['training']['batch_size'] if is_train else config['evaluation']['batch_size']
    return DataLoader(dataset, batch_size=batch_size, shuffle=is_train, collate_fn=eeg_collate_fn, num_workers=0)

def train_model(sentence_data: List[Dict], time_steps: int, config: Dict) -> EEGTextModel:
    """Train the model."""
    model = EEGTextModel(config, time_steps).to(config['training']['device'])
    dataloader = create_dataloader(sentence_data, model.tokenizer, config, time_steps, is_train=True)
    optimizer = AdamW(model.parameters(), lr=config['training']['learning_rate'])
    model.train()
    
    for epoch in range(config['training']['epochs']):
        total_loss = 0
        for eeg, input_ids, mlm_labels, attention_mask in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            eeg, input_ids, mlm_labels, attention_mask = (x.to(config['training']['device']) for x in (eeg, input_ids, mlm_labels, attention_mask))
            optimizer.zero_grad()
            outputs = model(eeg, input_ids, mlm_labels, attention_mask)
            outputs['loss'].backward()
            optimizer.step()
            total_loss += outputs['loss'].item()
        logger.info(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")
    
    torch.save(model.state_dict(), config['training']['model_save_path'])
    return model

def compute_metrics(true_texts: List[str], pred_texts: List[str], config: Dict) -> Dict:
    """Compute evaluation metrics."""
    metrics = {}
    bleu_scores = {f'bleu_{n}': [] for n in range(1, 5)}
    rouge_scores = []
    meteor_scores = []
    exact_matches = []
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    
    for true, pred in zip(true_texts, pred_texts):
        if not true.strip() or not pred.strip():
            continue
        true_tokens = true.split()
        pred_tokens = pred.split()
        for n in range(1, 5):
            weights = tuple(1.0 / n if i < n else 0 for i in range(4))
            bleu_scores[f'bleu_{n}'].append(sentence_bleu([true_tokens], pred_tokens, weights=weights))
        rouge = scorer.score(true, pred)
        rouge_scores.append(rouge)
        meteor_scores.append(meteor_score([true_tokens], pred.split()))
        exact_matches.append(true.strip() == pred.strip())
    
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

def evaluate_model(sentence_data: List[Dict], time_steps: int, config: Dict) -> None:
    """Evaluate the model."""
    model = EEGTextModel(config, time_steps)
    model.load_state_dict(torch.load(config['training']['model_save_path'], map_location=config['training']['device']))
    model = model.to(config['training']['device'])
    model.eval()
    dataloader = create_dataloader(sentence_data, model.tokenizer, config, time_steps, is_train=False)
    
    all_true_texts, all_pred_texts = [], []
    for eeg, input_ids, _, attention_mask in tqdm(dataloader, desc="Evaluating"):
        eeg, attention_mask = eeg.to(config['training']['device']), attention_mask.to(config['training']['device'])
        true_texts = model.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        pred_texts = model.generate_text(eeg, config['evaluation']['max_length'], temperature=0.8, top_k=40, top_p=0.9)
        all_true_texts.extend(true_texts)
        all_pred_texts.extend(pred_texts)
    
    metrics = compute_metrics(all_true_texts, all_pred_texts, config)
    for metric, value in metrics.items():
        logger.info(f"Average {metric.upper()}: {value:.4f}")

def main():
    """Main execution function."""
    setup_nltk()
    sentence_data, time_steps = load_and_group_data(CONFIG['data']['pkl_path'], CONFIG)
    train_data, test_data = split_data(sentence_data)
    
    tokenizer = GPT2TokenizerFast.from_pretrained(CONFIG['model']['gpt2_model'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    max_length = compute_max_length(train_data, tokenizer)
    CONFIG['model']['max_length'] = max_length
    CONFIG['evaluation']['max_length'] = max_length
    
    logger.info("Training model...")
    model = train_model(train_data, time_steps, CONFIG)
    
    logger.info("Evaluating model...")
    evaluate_model(test_data, time_steps, CONFIG)

if __name__ == "__main__":
    torch.cuda.empty_cache()
    main()