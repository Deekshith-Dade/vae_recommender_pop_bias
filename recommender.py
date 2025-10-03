import torch
from scipy import sparse
import pandas as pd
import os
from data import DataLoader
from models import MultiVAE
import numpy as np
import pandas as pd

class VAERecommender:
    def __init__(self, model_path, mapping_path, books_path, device="cpu"):
        self.model_path = model_path
        self.mapping_path = mapping_path
        self.device = torch.device(device)
        
        self.n_items, self.id_to_bookId_map, self.bookId_to_Id_map = self.load_item_mapping()
        self.book_details = pd.read_csv(books_path)
        
        p_dims = [200, 400, 1000, self.n_items]
        self.model = MultiVAE(p_dims).to(device)
        
        
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()
    
    def load_item_mapping(self):
        item_ids = []
        with open(os.path.join(self.mapping_path), 'r') as f:
            for line in f:
                item_ids.append(line.strip())
        id_to_bookId_map = {}
        bookId_to_Id_map = {}
        for i, id in enumerate(item_ids):
            id_to_bookId_map[i] = id
            bookId_to_Id_map[id] = i
        return len(item_ids), id_to_bookId_map, bookId_to_Id_map
        
    
    def predict_top_k(self, user_vector, k=10, exclude_read=True):
        with torch.no_grad():
            user_tensor = torch.FloatTensor(user_vector.toarray()).to(self.device)
            
            recon_batch, _, _ = self.model(user_tensor)
            predictions = recon_batch.cpu().numpy()[0]
            
            if exclude_read:
                read_books = user_vector.toarray()[0].nonzero()[0]
                predictions[read_books] = -float('inf')
            
            top_k_items = np.argsort(-predictions)[:k]
            top_k_scores = predictions[top_k_items]
            
            return top_k_items, top_k_scores
    
    def recommend(self, user_preferences: list, n_recommendations):
        # Convert user book IDs to internal indices
        user_vector = sparse.dok_matrix((1, self.n_items), dtype=np.float32)
        
        for book_id in user_preferences:
            if book_id in self.bookId_to_Id_map:
                idx = self.bookId_to_Id_map[book_id]
                user_vector[0, idx] = 1.0
        
        top_k_indices, top_k_scores = self.predict_top_k(user_vector, n_recommendations)
        
        recommendations = []
        for idx, score in zip(top_k_indices, top_k_scores):
            book_id = self.id_to_bookId_map[idx]
            book_info = self.book_details[self.book_details['book_id'] == int(book_id)]
            book_title = book_info['title'].values[0] if not book_info.empty else "Unknown Title"
            recommendations.append({
                'book_id': book_id,
                'book_title': book_title,
                'score': float(score)
            })
            
        return {"recommendations": recommendations}
        