import h5py
import numpy as np
import pickle
import os

# ---------- Configuration ----------
folder_path = r'C:\Users\praveen solanki\Desktop\DL\eeg2text\dataset\task1- NR\Matlab files'
output_pickle = 'DSLab/RAW_EEG_DATA.pkl'

start_file_index = 0        # Start from this file number (0 = first file)
max_files_to_process = None    # Set to None to process all from start_file_index
max_sentences_per_file = None  # Set to None to process all sentences per file

# ---------- Storage ----------
all_word_eeg_pairs = []
global_sentence_idx = 0  # This keeps track of total sentence index across files

# ---------- Loop Through .mat Files ----------
mat_files = [f for f in os.listdir(folder_path) if f.endswith('.mat')]
total_files = len(mat_files)

# Make sure indices are valid
end_index = total_files if max_files_to_process is None else start_file_index + max_files_to_process
files_to_process = mat_files[start_file_index:end_index]

print(f"\n🧠 Starting EEG extraction from {len(files_to_process)} file(s)...")
print(f"   ➤ From file index {start_file_index} to {end_index - 1}")

for file_idx, filename in enumerate(files_to_process, start=start_file_index):
    file_path = os.path.join(folder_path, filename)
    print(f"\n📂 [{file_idx + 1}/{total_files}] Processing file: {filename}")

    try:
        with h5py.File(file_path, 'r') as file:
            word_refs = file['sentenceData']['word']
            total_sentences = word_refs.shape[0]

            # Apply sentence limit if specified
            num_sentences_to_process = min(total_sentences, max_sentences_per_file or total_sentences)

            for local_sentence_idx in range(num_sentences_to_process):
                try:
                    word_group_ref = word_refs[local_sentence_idx][0]
                    word_group = file[word_group_ref]

                    content_refs = word_group['content'][()]
                    rawEEG_refs = word_group['rawEEG'][()]

                    valid_word_idx = 0  # Reset for each sentence

                    for i in range(len(content_refs)):
                        try:
                            # Decode word
                            word_ref = content_refs[i][0]
                            word_bytes = file[word_ref][()]
                            word_str = word_bytes.tobytes().decode('utf-16le')

                            # Get raw EEG
                            eeg_ref = rawEEG_refs[i][0]
                            eeg_obj = file[eeg_ref]
                            eeg_data_or_ref = eeg_obj[()]

                            if isinstance(eeg_data_or_ref, np.ndarray) and eeg_data_or_ref.dtype.kind == 'O':
                                sub_ref = eeg_data_or_ref[0]
                                if isinstance(sub_ref, np.ndarray):
                                    sub_ref = sub_ref[0]
                                eeg_data = file[sub_ref][()]
                            else:
                                eeg_data = eeg_data_or_ref

                            eeg_data = np.squeeze(eeg_data)

                            if isinstance(eeg_data, np.ndarray) and eeg_data.ndim == 2:
                                all_word_eeg_pairs.append({
                                    'word': word_str,
                                    'eeg': eeg_data,
                                    'file': filename,
                                    'sentence_idx': global_sentence_idx,  # Global index
                                    'word_idx': valid_word_idx           # Local to sentence
                                })
                                print(f"  ✔ Word: {word_str} | EEG shape: {eeg_data.shape} | Sentence idx: {global_sentence_idx}, Word idx: {valid_word_idx}")
                                valid_word_idx += 1
                            else:
                                print(f"  ❌ Malformed EEG for word '{word_str}' — Skipped")

                        except Exception as e:
                            print(f"  ⚠️ Error at word index {i}, sentence {global_sentence_idx}: {e}")

                    global_sentence_idx += 1  # Increment after processing each sentence

                except Exception as e:
                    print(f"⚠️ Error at sentence index {global_sentence_idx}: {e}")
                    global_sentence_idx += 1  # Still increment even if that sentence failed

    except Exception as e:
        print(f"❌ Failed to load {filename}: {e}")

# ---------- Save All Data to Pickle ----------
with open(output_pickle, 'wb') as f:
    pickle.dump(all_word_eeg_pairs, f)

print(f"\n✅ Saved {len(all_word_eeg_pairs)} word-EEG pairs to '{output_pickle}'")
print(f"\n🧾 Total sentences processed: {global_sentence_idx}")
print(all_word_eeg_pairs[:1])  # Optional preview
