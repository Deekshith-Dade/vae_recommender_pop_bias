import torch
import numpy as np
from scipy import sparse
import pandas as pd
import os
from data import DataLoader
import random
from models import MultiVAE  # Import the model class

def load_trained_model(model_path):
    """Load the trained model"""
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    # Initialize data loader to get the number of items
    loader = DataLoader('data')
    n_items = loader.load_n_items()
    
    # Define model architecture (same as in main.py)
    p_dims = [200, 400, 1000, n_items]
    
    # Create a new model instance
    model = MultiVAE(p_dims).to(device)
    
    # Load the saved state dictionary
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    
    model.eval()  # Set to evaluation mode
    return model, device

def get_user_ratings(user_data, n_items):
    """Convert user ratings to model input format"""
    rows = np.array([0])  # Single user, so index is 0
    cols = user_data['book_id'].values
    data = np.ones_like(rows)
    
    # Create sparse matrix
    user_matrix = sparse.csr_matrix((data, (rows, cols)), 
                                  shape=(1, n_items),
                                  dtype='float64')
    return user_matrix

def predict_top_k(model, user_vector, device, k=10, exclude_read=True):
    """Get top-k recommendations for a user"""
    with torch.no_grad():
        # Convert to torch tensor
        user_tensor = torch.FloatTensor(user_vector.toarray()).to(device)
        
        # Get model predictions
        import pdb; pdb.set_trace()
        recon_batch, _, _ = model(user_tensor)
        predictions = recon_batch.cpu().numpy()[0]
        
        # Exclude already read books
        if exclude_read:
            read_books = user_vector.toarray()[0].nonzero()[0]
            predictions[read_books] = -float('inf')
        
        # Get top k items
        top_k_items = np.argsort(-predictions)[:k]
        top_k_scores = predictions[top_k_items]
        
        return top_k_items, top_k_scores

def load_item_mapping(pro_dir):
    """Load book ID mapping"""
    item_ids = []
    with open(os.path.join(pro_dir, 'unique_sid.txt'), 'r') as f:
        for line in f:
            item_ids.append(line.strip())  # Remove strip() if book_ids are integers
    return item_ids

def get_book_titles(book_ids, books_df):
    """Get book titles and genres for given book IDs"""
    return books_df[books_df['book_id'].isin(book_ids)][['book_id', 'title', 'genre']]

def get_book_details(book_ids, books_df):
    """Get book titles and genres for given book IDs"""
    # Convert book_ids to the same type as in DataFrame
    book_ids = [str(id) for id in book_ids]  # or [int(id) for id in book_ids]
    
    # Add debug print
    print(f"Looking up books with IDs: {book_ids[:5]}")
    print(f"Sample of books_df book_ids: {books_df['book_id'].head().tolist()}")
    
    matches = books_df[books_df['book_id'].isin(book_ids)]
    print(f"Found {len(matches)} matches")
    
    return matches[['book_id', 'title', 'genre']]

def main():
    # Parameters
    MODEL_PATH = '/Users/deekshith/Documents/Projects/VAE/14.pt'
    DATA_DIR = 'data'  # Changed to match our data directory
    TOP_K = 10

    # Load the trained model
    model, device = load_trained_model(MODEL_PATH)
    
    # Load data helper
    loader = DataLoader(DATA_DIR)
    n_items = loader.n_items
    
    # Load test data
    test_data_tr, test_data_te = loader.load_data('test')
    
    # Select a random user from test data
    num_users = test_data_tr.shape[0]
    user_idx = random.randint(0, num_users-1)  # Random user
    user_idx = 5488
    print(f"\nAnalyzing User #{user_idx} out of {num_users} test users")
    import pdb; pdb.set_trace()
    user_vector = test_data_tr[user_idx].toarray()
    user_vector = sparse.csr_matrix(user_vector)
    
    # Get recommendations
    top_k_items, top_k_scores = predict_top_k(model, user_vector, device, k=TOP_K, exclude_read=True)
    
    # Load item mapping and book data
    item_ids = load_item_mapping(os.path.join(DATA_DIR, 'pro_sg'))
    books_df = pd.read_csv(os.path.join(DATA_DIR, 'books.csv'))
    
    # Convert book_id column to string (or int, depending on your data)
    books_df['book_id'] = books_df['book_id'].astype(str)  # or .astype(int)
    
    # Debug prints
    print(f"Loading books from: {os.path.join(DATA_DIR, 'books.csv')}")
    print(f"Books DataFrame shape: {books_df.shape}")
    print(f"Sample book IDs being looked up: {item_ids[:5]}")
    print(f"Columns in books_df: {books_df.columns.tolist()}")
    
    # Add this debug code in main()
    sample_book_id = item_ids[0]
    print(f"\nDetailed debug for first book:")
    print(f"Looking for book_id: {sample_book_id} (type: {type(sample_book_id)})")
    print(f"First few book_ids in DataFrame: {books_df['book_id'].head().tolist()}")
    print(f"Their types: {[type(x) for x in books_df['book_id'].head()]}")
    matching = books_df[books_df['book_id'] == sample_book_id]
    print(f"Found matches: {len(matching)}")
    if len(matching) > 0:
        print(matching[['book_id', 'title']].to_string())
    
    # Print user's read books - simplified
    user_books = [item_ids[idx] for idx in np.nonzero(user_vector.toarray()[0])[0]]
    read_df = get_book_details(user_books, books_df)
    
    print("\nUser's Reading History:")
    print("=====================")
    for _, row in read_df.iterrows():
        print(f"{row['title']} ({row['genre']})")

    # Print recommendations - simplified
    print("\nBook Recommendations:")
    print("===================")
    recommended_books = [item_ids[idx] for idx in top_k_items]
    recommendations_df = get_book_details(recommended_books, books_df)
    
    for book_id, score, (_, row) in zip(recommended_books, top_k_scores, recommendations_df.iterrows()):
        print(f"{row['title']} ({row['genre']}) - {score:.2f}")

if __name__ == "__main__":
    main()
