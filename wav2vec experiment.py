import pickle
import numpy as np
import torch
import os
from collections import defaultdict
from datasets import Dataset, DatasetDict
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Trainer, TrainingArguments
import evaluate
import uuid
import tempfile

# ---------- Configuration ----------
pickle_file = r'C:\Users\praveen solanki\Desktop\DL\eeg2text\Complete\resampled_40_percent_last.pkl'
sampling_rate = 500  # EEG sampling rate in Hz
num_channels = 105  # Number of EEG channels
model_name = "facebook/wav2vec2-base-960h"  # Pretrained Wav2Vec2 model
output_dir = "./eeg2text_model"
num_epochs = 10
batch_size = 4
learning_rate = 1e-4
temp_dir = "./temp_eeg_data"  # Directory for temporary EEG files

# ---------- Create Temporary Directory ----------
os.makedirs(temp_dir, exist_ok=True)

# ---------- Load EEG Data ----------
try:
    with open(pickle_file, 'rb') as f:
        eeg_data = pickle.load(f)
    print(f"✅ Loaded {len(eeg_data)} word-EEG pairs from '{pickle_file}'")
except FileNotFoundError:
    raise FileNotFoundError(f"❌ File '{pickle_file}' not found.")
except Exception as e:
    raise Exception(f"⚠️ Error loading file: {e}")

# ---------- Group by Sentence Index ----------
sentence_groups = defaultdict(list)
for item in eeg_data:
    sentence_groups[item['sentence_idx']].append(item)

# ---------- Prepare Dataset ----------
data = {"eeg_file": [], "text": []}
for sentence_idx, items in sorted(sentence_groups.items()):
    # Sort by word_idx to ensure correct order
    items = sorted(items, key=lambda x: x['word_idx'])
    
    # Construct sentence
    sentence = ' '.join(item['word'] for item in items)
    
    # Concatenate EEG segments for the sentence
    eeg_segments = [item['eeg'].T.astype(np.float32) for item in items]  # Transpose [timestamps, 105] to [105, timestamps]
    eeg_concat = np.concatenate(eeg_segments, axis=1)  # Shape: [105, timestamps]
    
    # Save EEG data to temporary file
    temp_file = os.path.join(temp_dir, f"eeg_{sentence_idx}_{uuid.uuid4().hex}.npy")
    np.save(temp_file, eeg_concat)
    
    data["eeg_file"].append(temp_file)
    data["text"].append(sentence)

# Convert to Hugging Face Dataset
dataset = Dataset.from_dict(data)
dataset = dataset.train_test_split(test_size=0.2, seed=42)  # Split into train/validation

# ---------- Load Model and Processor ----------
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name)

# Adjust sampling rate
processor.feature_extractor.sampling_rate = sampling_rate

# ---------- Modify Convolutional Layer for 105 Channels ----------
model.wav2vec2.feature_extractor.conv_layers[0].conv = torch.nn.Conv1d(
    in_channels=num_channels,  # 105 EEG channels
    out_channels=512,  # Match original architecture
    kernel_size=10,
    stride=5,
    padding=5
)

# Reinitialize weights for the modified layer
def initialize_conv_layer(layer):
    torch.nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
    if layer.bias is not None:
        torch.nn.init.zeros_(layer.bias)

initialize_conv_layer(model.wav2vec2.feature_extractor.conv_layers[0].conv)

# ---------- Preprocess Data ----------
def preprocess_data(batch):
    # Load EEG from files
    eeg_tensors = [torch.tensor(np.load(eeg_file), dtype=torch.float32) for eeg_file in batch["eeg_file"]]
    
    # Pad EEG sequences to the same length
    max_length = max(eeg.shape[1] for eeg in eeg_tensors)  # Max timestamps
    padded_eegs = [
        torch.nn.functional.pad(eeg, (0, max_length - eeg.shape[1]), value=0)
        for eeg in eeg_tensors
    ]
    inputs = torch.stack(padded_eegs)  # Shape: [batch, channels, timestamps]
    
    # Debug: Verify inputs
    print("Debug: preprocess inputs type:", type(inputs), "shape:", inputs.shape)
    
    # Tokenize text
    labels = processor.tokenizer(
        batch["text"],
        padding=True,
        truncation=True,
        return_tensors="pt"
    )
    
    batch["input_values"] = inputs
    batch["labels"] = labels.input_ids
    return batch

# Apply preprocessing to each split
dataset["train"] = dataset["train"].map(
    preprocess_data,
    batched=True,
    batch_size=4,
    remove_columns=["eeg_file", "text"],
    load_from_cache_file=False
)
dataset["test"] = dataset["test"].map(
    preprocess_data,
    batched=True,
    batch_size=4,
    remove_columns=["eeg_file", "text"],
    load_from_cache_file=False
)

# ---------- Data Collator ----------
def data_collator(features):
    input_values = [f["input_values"] for f in features]
    labels = [f["labels"] for f in features]
    
    # Debug: Check input_values
    print("Debug: input_values[0] type:", type(input_values[0]))
    if not isinstance(input_values[0], torch.Tensor):
        print("Debug: Converting input_values to tensors")
        input_values = [torch.tensor(x, dtype=torch.float32) for x in input_values]
    
    # Stack input_values
    input_values = torch.stack(input_values)  # Shape: [batch, channels, timestamps]
    
    # Pad labels
    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in labels],
        batch_first=True,
        padding_value=processor.tokenizer.pad_token_id
    )
    
    return {
        "input_values": input_values,
        "labels": labels
    }

# ---------- Training Arguments ----------
training_args = TrainingArguments(
    output_dir=output_dir,
    eval_strategy="steps",
    learning_rate=learning_rate,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    num_train_epochs=num_epochs,
    save_steps=500,
    eval_steps=500,
    logging_dir="./logs",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="wer"
)

# ---------- Compute Metrics ----------
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions.argmax(-1)
    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# ---------- Trainer ----------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# ---------- Train ----------
print("Starting fine-tuning...")
trainer.train()
print("✅ Fine-tuning complete.")

# ---------- Save Model ----------
model.save_pretrained(output_dir)
processor.save_pretrained(output_dir)
print(f"✅ Model and processor saved to '{output_dir}'")

# ---------- Test Inference ----------
def test_inference(eeg_data, text):
    # Preprocess single EEG sample
    eeg_tensor = torch.tensor(eeg_data, dtype=torch.float32).unsqueeze(0)  # Shape: [1, channels, timestamps]
    
    # Run inference
    with torch.no_grad():
        logits = model(eeg_tensor).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    
    print(f"True Text: {text}")
    print(f"Predicted: {transcription}")

# Test on a sample
sample_idx = 0
eeg_data_sample = np.load(data["eeg_file"][sample_idx])  # Load from file
test_inference(eeg_data_sample, data["text"][sample_idx])

# ---------- Clean Up Temporary Files ----------
import shutil
shutil.rmtree(temp_dir, ignore_errors=True)
print(f"✅ Cleaned up temporary directory '{temp_dir}'")