import gzip
import json
import pandas as pd
from tqdm import tqdm
import os

def load_books_data(filename):
    """Load books data and extract relevant fields."""
    books_data = []
    with gzip.open(filename, 'rt', encoding='utf-8') as f:
        for line in tqdm(f, desc="Processing books"):
            try:
                book = json.loads(line.strip())
                # Extract relevant fields
                
                books_data.append({
                    'book_id': book['book_id'],
                    'title': book['title'],
                    'isbn': book['isbn'],
                    'authors': book['authors'],
                    'url': book['url'],
                    'num_pages': book['num_pages'],
                    'image_url': book['image_url'],
                    'publication_year': book['publication_year'],
                    'publisher': book['publisher'],
                    'average_rating': book['average_rating'],
                    'ratings_count': book['ratings_count'],
                })
            except json.JSONDecodeError:
                continue
            except KeyError as e:
                print(f"Missing key in book data: {e}")
                continue
    return pd.DataFrame(books_data)

def load_ratings_data(interactions_file):
    """Load ratings data from interactions file."""
    ratings_data = []
    
    # Process interactions file
    with gzip.open(interactions_file, 'rt', encoding='utf-8') as f:
        for line in tqdm(f, desc="Processing interactions"):
            try:
                interaction = json.loads(line.strip())
                
                if interaction['rating'] > 0:  # Only include actual ratings
                    
                    ratings_data.append({
                        'user_id': interaction['user_id'],
                        'book_id': interaction['book_id'],
                        'rating': interaction['rating']
                    })
            except json.JSONDecodeError:
                continue
            except KeyError as e:
                print(f"Missing key in rating data: {e}")
                continue
    
    return pd.DataFrame(ratings_data)

def load_ratings_csv(interactions_file):
    """Load ratings data from CSV file."""
    try:
        # Use pandas to read the CSV file directly
        df = pd.read_csv(interactions_file, encoding='utf-8')
        import pdb; pd.set_trace()
        
        # Filter out rows with ratings <= 0 if needed
        df = df[df['rating'] > 0] if 'rating' in df.columns else df
        
        # Ensure required columns exist
        required_columns = ['user_id', 'book_id', 'rating']
        if not all(col in df.columns for col in required_columns):
            missing_cols = [col for col in required_columns if col not in df.columns]
            print(f"Warning: Missing required columns in CSV: {missing_cols}")
        
        return df
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return pd.DataFrame(columns=['user_id', 'book_id', 'rating'])  # Return empty DataFrame on error

def main():
    # File paths
    data_dir = "data"
    books_file = f'{data_dir}/goodreads_books.json.gz'
    interactions_file = f'{data_dir}/goodreads_interactions_history_biography.json.gz'
    
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    # Load and process books data
    print("Processing books data...")
    books_df = load_books_data(books_file)
    books_df = books_df.drop_duplicates(subset=['book_id'])
    
    # Load and process ratings data
    print("Processing ratings data...")
    ratings_df = load_ratings_data(interactions_file)
    ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'book_id'])
    
    # Print some statistics before saving
    print("\nDataset Statistics:")
    print(f"Number of unique books: {len(books_df)}")
    print(f"Number of unique users: {ratings_df['user_id'].nunique()}")
    print(f"Number of ratings: {len(ratings_df)}")
    print(f"Average ratings per user: {len(ratings_df) / ratings_df['user_id'].nunique():.2f}")
    print(f"Average ratings per book: {len(ratings_df) / len(books_df):.2f}")
    
    # Save to CSV files
    print("\nSaving to CSV files...")
    books_df.to_csv(f'{data_dir}/books2.csv', index=False)
    ratings_df.to_csv(f'{data_dir}/ratings.csv', index=False)
    
    print(f"\nFinal Dataset Shapes:")
    print(f"Books dataset shape: {books_df.shape}")
    print(f"Ratings dataset shape: {ratings_df.shape}")
    
    # Verify the saved files
    print("\nVerifying saved files...")
    try:
        pd.read_csv(f'{data_dir}/books.csv')
        pd.read_csv(f'{data_dir}/ratings.csv')
        print("Files successfully saved and verified!")
    except Exception as e:
        print(f"Error verifying saved files: {e}")

if __name__ == "__main__":
    main()