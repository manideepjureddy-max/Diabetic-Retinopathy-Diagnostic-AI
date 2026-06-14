import pandas as pd
from data_preprocessing import get_dataloader

print("📊 1. Reading the Raw CSV...")
df = pd.read_csv('../data/train.csv') # Adjust path if needed
print(df[['image', 'diagnosis']].head())

print("\n📦 2. X-Raying the DataLoader...")
dataset_output = get_dataloader('../data/train_images', '../data/train.csv', batch_size=4)
dl = dataset_output[0] if isinstance(dataset_output, (tuple, list)) else dataset_output

batch = next(iter(dl))
print("\nKeys in batch:", batch.keys())

if 'label' in batch:
    print("Label Tensor:", batch['label'])
else:
    print("❌ NO LABEL KEY FOUND IN DICTIONARY!")