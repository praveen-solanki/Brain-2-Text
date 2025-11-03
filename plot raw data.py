import h5py

file_path = r'C:\Users\praveen solanki\Desktop\DL\eeg2text\dataset\task1- NR\Matlab files\resultsYAC_NR.mat'

with h5py.File(file_path, 'r') as file:
    print("Top-level keys:")
    for key in file.keys():
        print(f" - {key}")

    print("\nInside 'sentenceData':")
    sentence_data = file['sentenceData']
    for key in sentence_data.keys():
        print(f" - {key} : {sentence_data[key]}")

    print("\nType of sentence_data['word']:", type(sentence_data['word']))
    print("Shape of sentence_data['word']:", sentence_data['word'].shape)

    word_refs = sentence_data['word']
    print("\nType of word_refs[0][0]:", type(word_refs[0][0]))
    print("Value of word_refs[0][0]:", word_refs[0][0])

print("#####################333")



import h5py

file_path = r'C:\Users\praveen solanki\Desktop\DL\eeg2text\dataset\task1- NR\Matlab files\resultsYAC_NR.mat'

with h5py.File(file_path, 'r') as file:
    word_refs = file['sentenceData']['word']
    first_ref = word_refs[0][0]
    content_dataset = file[first_ref]['content']
    content_refs = content_dataset[()]  # 2D array of refs

    words = []
    for ref in content_refs:
        word_ref = ref[0]
        word_dataset = file[word_ref]
        word_bytes = word_dataset[()]
        word_str = word_bytes.tobytes().decode('utf-16le')  # Correct encoding
        words.append(word_str)

    print("Decoded sentence:", ' '.join(words))
