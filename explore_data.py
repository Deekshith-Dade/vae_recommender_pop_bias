import pandas as pd
import json
import gzip

def peek_json_gz(filepath):
    print(f"\n{'='*80}")
    print(f"Looking inside: {filepath.split('/')[-1]}")
    print(f"{'='*80}")
    
    # Read first 3 records
    data = []
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < 3:
                data.append(json.loads(line))
    
    # Count total records
    count = 0
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for _ in f:
            count += 1
    
    print(f"\nTotal records in file: {count:,}")
    print("\nExample of data structure:")
    for i, record in enumerate(data, 1):
        print(f"\nRecord {i}:")
        for key, value in record.items():
            # Truncate long values for cleaner output
            if isinstance(value, str) and len(value) > 100:
                value = value[:100] + "..."
            print(f"{key}: {value}")

def peek_csv(filepath):
    print(f"\n{'='*80}")
    print(f"Looking inside: {filepath.split('/')[-1]}")
    print(f"{'='*80}")
    
    # Read first 3 records
    df = pd.read_csv(filepath, nrows=3)
    
    # Get total count without loading entire file
    count = sum(1 for _ in open(filepath)) - 1  # subtract 1 for header
    
    print(f"\nTotal records in file: {count:,}")
    print("\nColumns:", list(df.columns))
    print("\nExample of data structure:")
    print(df.to_string())

# Files to explore
files = [
    '/scratch/general/vast/u1475870/vae-cf-pytorch/data/goodreads_books.json.gz',
    '/scratch/general/vast/u1475870/vae-cf-pytorch/data/goodreads_interactions.csv',
    '/scratch/general/vast/u1475870/vae-cf-pytorch/data/goodreads_book_genres_initial.json.gz'
]

for file in files:
    try:
        if file.endswith('.csv'):
            peek_csv(file)
        else:
            peek_json_gz(file)
    except Exception as e:
        print(f"\nError reading {file.split('/')[-1]}: {str(e)}") 