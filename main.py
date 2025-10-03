import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import datetime

from tensorboardX import SummaryWriter
from scipy import sparse
import models
import data
import metric

parser = argparse.ArgumentParser(description='PyTorch Variational Autoencoders for Collaborative Filtering')
parser.add_argument('--data', type=str, default='data',
                    help='Goodreads dataset location')
parser.add_argument('--lr', type=float, default=1e-4,
                    help='initial learning rate')
parser.add_argument('--wd', type=float, default=0.00,
                    help='weight decay coefficient')
parser.add_argument('--batch_size', type=int, default=1000,
                    help='batch size')
parser.add_argument('--epochs', type=int, default=200,
                    help='upper epoch limit')
parser.add_argument('--total_anneal_steps', type=int, default=200000,
                    help='the total number of gradient updates for annealing')
parser.add_argument('--anneal_cap', type=float, default=0.2,
                    help='largest annealing parameter')
parser.add_argument('--seed', type=int, default=1111,
                    help='random seed')
parser.add_argument('--cuda', action='store_true',
                    help='use CUDA')
parser.add_argument('--dataparallel', action='store_true',
                    help='use DataParallel for multi-GPU training')
parser.add_argument('--mps', action='store_true',
                    help='use MPS (Apple Silicon)')
parser.add_argument('--log_interval', type=int, default=25, metavar='N',
                    help='report interval')
parser.add_argument('--save', type=str, default='models',
                    help='path to save the final model')
parser.add_argument('--pop_penalty', type=float, default=0.0,
                    help='coefficient for popularity penalty term in loss function (0.0 to disable)')
parser.add_argument('--use_pop_penalty', action='store_true',
                    help='use popularity penalty in loss function')
args = parser.parse_args()

# Set the random seed manually for reproductibility.
torch.manual_seed(args.seed)

# Device selection logic
if torch.backends.mps.is_available() and args.mps:
    device = torch.device("mps")
elif torch.cuda.is_available() and args.cuda:
    device = torch.device("cuda")
    if args.dataparallel and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for DataParallel training")
else:
    device = torch.device("cpu")
    if torch.cuda.is_available() and not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")
    elif torch.backends.mps.is_available() and not args.mps:
        print("WARNING: You have an MPS device, so you should probably run with --mps")

###############################################################################
# Load data
###############################################################################

loader = data.DataLoader(args.data)

n_items = loader.load_n_items()
train_data = loader.load_data('train')
# train_data is a sparse matrix where:
# - Each row represents a user
# - Each column represents an item
# - Values are typically 1 (user interacted) or 0 (no interaction)
vad_data_tr, vad_data_te = loader.load_data('validation')
test_data_tr, test_data_te = loader.load_data('test')

N = train_data.shape[0]
idxlist = list(range(N))

# Calculate item counts and popularity for metrics
item_counts = np.array(train_data.sum(axis=0)).flatten()
count_weight = torch.FloatTensor(item_counts / sum(item_counts))
play_count = torch.FloatTensor(item_counts)

# Calculate item popularity for the popularity penalty
if args.use_pop_penalty or args.pop_penalty > 0:
    counts = np.array(train_data.sum(axis=0)).flatten()
    c_min, c_max = counts.min(), counts.max()
    # λ_i = 1 − (ω(i) − min ω)/(max ω − min ω)
    lambda_i = 1.0 - (counts - c_min) / (c_max - c_min)
    pop_weights = torch.FloatTensor(lambda_i).to(device)
    print("Using popularity penalty in loss function")
    print(f"Popularity penalty coefficient: {args.pop_penalty}")
else:
    pop_weights = None

###############################################################################
# Build the model
###############################################################################

p_dims = [200, 400, 1000, n_items]  # Compresses to 200 dimensions
model = models.MultiVAE(p_dims).to(device)

# Wrap model with DataParallel if using multiple GPUs
if args.dataparallel and torch.cuda.is_available() and torch.cuda.device_count() > 1:
    print(f"Wrapping model with DataParallel on {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)

optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
criterion = models.loss_function

###############################################################################
# Training code
###############################################################################

# TensorboardX Writer

writer = SummaryWriter()

def sparse2torch_sparse(data):
    """
    Convert scipy sparse matrix to torch sparse tensor with L2 Normalization
    This is much faster than naive use of torch.FloatTensor(data.toarray())
    https://discuss.pytorch.org/t/sparse-tensor-use-cases/22047/2
    """
    samples = data.shape[0]
    features = data.shape[1]
    coo_data = data.tocoo()
    indices = torch.LongTensor([coo_data.row, coo_data.col])
    row_norms_inv = 1 / np.sqrt(data.sum(1))
    row2val = {i : row_norms_inv[i].item() for i in range(samples)}
    values = np.array([row2val[r] for r in coo_data.row])
    t = torch.sparse.FloatTensor(indices, torch.from_numpy(values).float(), [samples, features])
    return t

def naive_sparse2tensor(data):
    return torch.FloatTensor(data.toarray())

# Function to calculate popularity bias
def calc_pop_bias(pcounts):
    popb = []
    for row in pcounts:
        popb_iter = row[0]
        for j in np.arange(1, len(row), 1):
            popb_iter += (row[j] / np.log2(j + 1))
        row_sorted = -np.sort(-row)
        ipopb_iter = row_sorted[0]
        for j in np.arange(1, len(row_sorted), 1):
            ipopb_iter += (row_sorted[j] / np.log2(j + 1))
        popb.append(popb_iter / ipopb_iter)
    return popb

# Function to calculate attention relevance
def att_rel(logit, data_tr, count_weight, play_count, cuda, k=10, p=0.5):
    # Get sorted indices in descending order
    sort_rel, idx_rel = torch.sort(logit, descending=True)

    # Count and count_norm repeated in the logit format
    cnt = count_weight.repeat(logit.shape[0]).view(logit.shape)
    pcount = play_count.repeat(logit.shape[0]).view(logit.shape)
    if cuda:
        cnt = cnt.to('cuda')
        pcount = pcount.to('cuda')
    
    indexes = torch.tensor(range(k))
    if cuda:
        indexes = indexes.to('cuda')
    
    cnt = torch.index_select(torch.gather(cnt, 1, idx_rel), 1, indexes)
    pcount = torch.index_select(torch.gather(pcount, 1, idx_rel), 1, indexes)

    return cnt.cpu().detach().numpy(), pcount.cpu().detach().numpy()

def train():
    model.train()
    train_loss = 0.0
    global update_count
    np.random.shuffle(idxlist)
    
    # Calculate effective batch size - increase if using DataParallel
    effective_batch_size = args.batch_size
    if args.dataparallel and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        # Scale batch size by number of GPUs for efficiency
        effective_batch_size = args.batch_size * torch.cuda.device_count()
    
    # For logging popularity bias and attention relevance
    pop_bias_avg = 0.0
    att_rel_counts_avg = 0.0
    att_rel_pcounts_avg = 0.0
    total_batches = 0
    
    for batch_idx, start_idx in enumerate(range(0, N, effective_batch_size)):
        end_idx = min(start_idx + effective_batch_size, N)
        print(f"Training batch {batch_idx + 1}/{(N // effective_batch_size) + 1}", end='\r')
        
        optimizer.zero_grad()
        # Get a batch of user interactions
        data = train_data[idxlist[start_idx:end_idx]]
        data = naive_sparse2tensor(data).to(device)

        # Forward pass through the VAE
        recon_batch, mu, logvar = model(data)
        
        # Calculate loss with annealing
        if args.total_anneal_steps > 0:
            anneal = min(args.anneal_cap, 
                         1. * update_count / args.total_anneal_steps)
        else:
            anneal = args.anneal_cap
            
        # Use the popularity penalty if enabled
        loss = criterion(recon_batch, data, mu, logvar, anneal=anneal, 
                         pop_weights=pop_weights, 
                         pop_penalty_coef=args.pop_penalty if args.use_pop_penalty else 0.0)
        
        # Calculate popularity bias and attention relevance metrics
        with torch.no_grad():
            # Get attention relevance counts
            att_counts, att_pcounts = att_rel(recon_batch, data, count_weight, play_count, 
                                              args.cuda, k=10, p=0.5)
            
            # Calculate popularity bias
            pop_bias = np.mean(calc_pop_bias(att_pcounts))
            att_rel_counts = np.mean(att_counts)
            att_rel_pcounts = np.mean(att_pcounts)
            
            # Accumulate for averaging
            pop_bias_avg += pop_bias
            att_rel_counts_avg += att_rel_counts
            att_rel_pcounts_avg += att_rel_pcounts
            total_batches += 1
        
        # Backpropagate and update weights
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        update_count += 1
        
        if batch_idx % args.log_interval == 0 and batch_idx > 0:
            writer.add_scalar('data/train_loss', loss.item(), update_count)
            writer.add_scalar('data/pop_bias', pop_bias, update_count)
            writer.add_scalar('data/att_rel_counts', att_rel_counts, update_count)
            writer.add_scalar('data/att_rel_pcounts', att_rel_pcounts, update_count)
            
    # Calculate averages over the epoch
    pop_bias_avg /= total_batches
    att_rel_counts_avg /= total_batches
    att_rel_pcounts_avg /= total_batches
    
    # Return all metrics for the epoch
    return train_loss / ((N // effective_batch_size) + 1), pop_bias_avg, att_rel_counts_avg, att_rel_pcounts_avg

def evaluate(data_tr, data_te):
    # Computes various recommendation metrics:
    # - NDCG@100 (Normalized Discounted Cumulative Gain)
    # - Recall@20
    # - Recall@50
    # Turn on evaluation mode
    model.eval()
    total_loss = 0.0
    global update_count
    e_idxlist = list(range(data_tr.shape[0]))
    e_N = data_tr.shape[0]
    n100_list = []
    r20_list = []
    r50_list = []
    
    # For logging popularity bias and attention relevance
    pop_bias_list = []
    att_rel_counts_list = []
    att_rel_pcounts_list = []
    
    # Use larger batch size for evaluation if using DataParallel
    eval_batch_size = args.batch_size
    if args.dataparallel and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        eval_batch_size = args.batch_size * torch.cuda.device_count()
    
    with torch.no_grad():
        for start_idx in range(0, e_N, eval_batch_size):
            end_idx = min(start_idx + eval_batch_size, e_N)
            data = data_tr[e_idxlist[start_idx:end_idx]]
            heldout_data = data_te[e_idxlist[start_idx:end_idx]]

            data_tensor = naive_sparse2tensor(data).to(device)

            if args.total_anneal_steps > 0:
                anneal = min(args.anneal_cap, 
                            1. * update_count / args.total_anneal_steps)
            else:
                anneal = args.anneal_cap

            recon_batch, mu, logvar = model(data_tensor)

            # Apply the same loss as in training, including popularity penalty if enabled
            loss = criterion(recon_batch, data_tensor, mu, logvar, anneal,
                            pop_weights=pop_weights,
                            pop_penalty_coef=args.pop_penalty if args.use_pop_penalty else 0.0)
            total_loss += loss.item()
            
            # Calculate popularity bias and attention relevance metrics
            att_counts, att_pcounts = att_rel(recon_batch, data_tensor, count_weight, play_count, 
                                          args.cuda, k=10, p=0.5)
            
            # Calculate popularity bias for each batch item
            pop_bias_batch = calc_pop_bias(att_pcounts)
            
            # Add batch metrics to lists
            pop_bias_list.append(np.mean(pop_bias_batch))
            att_rel_counts_list.append(np.mean(att_counts))
            att_rel_pcounts_list.append(np.mean(att_pcounts))

            # Exclude examples from training set for evaluation metrics
            recon_batch_np = recon_batch.cpu().numpy()
            recon_batch_np[data.nonzero()] = -np.inf

            n100 = metric.NDCG_binary_at_k_batch(recon_batch_np, heldout_data, 100)
            r20 = metric.Recall_at_k_batch(recon_batch_np, heldout_data, 20)
            r50 = metric.Recall_at_k_batch(recon_batch_np, heldout_data, 50)

            n100_list.append(n100)
            r20_list.append(r20)
            r50_list.append(r50)
 
    total_loss /= len(range(0, e_N, eval_batch_size))
    n100_list = np.concatenate(n100_list)
    r20_list = np.concatenate(r20_list)
    r50_list = np.concatenate(r50_list)

    return (total_loss, np.mean(n100_list), np.mean(r20_list), np.mean(r50_list), 
            np.mean(pop_bias_list), np.mean(att_rel_counts_list), np.mean(att_rel_pcounts_list))


best_n100 = -np.inf
update_count = 0

# At any point you can hit Ctrl + C to break out of training early.
today = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
print(f"Saving models to {args.save} with date {today}")
try:
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        train_loss, pop_bias_avg, att_rel_counts_avg, att_rel_pcounts_avg = train()
        val_loss, n100, r20, r50, val_pop_bias_avg, val_att_rel_counts_avg, val_att_rel_pcounts_avg = evaluate(vad_data_tr, vad_data_te)
        print('-' * 89)
        print('| end of epoch {:3d} | time: {:4.2f}s | train loss {:.4f} | valid loss {:.4f} | '
                'n100 {:.3f} | r20 {:.3f} | r50 {:.3f} | pop_bias {:.3f} | att_rel_counts {:.3f} | att_rel_pcounts {:.3f}'.format(
                    epoch, time.time() - epoch_start_time, train_loss, val_loss,
                    n100, r20, r50, pop_bias_avg, att_rel_counts_avg, att_rel_pcounts_avg))
        print('-' * 89)

        n_iter = epoch * len(range(0, N, args.batch_size))
        writer.add_scalars('data/loss', {'train': train_loss, 'valid': val_loss}, n_iter)
        writer.add_scalar('data/n100', n100, n_iter)
        writer.add_scalar('data/r20', r20, n_iter)
        writer.add_scalar('data/r50', r50, n_iter)
        writer.add_scalar('data/pop_bias_avg', pop_bias_avg, n_iter)
        writer.add_scalar('data/att_rel_counts_avg', att_rel_counts_avg, n_iter)
        writer.add_scalar('data/att_rel_pcounts_avg', att_rel_pcounts_avg, n_iter)

        # Save the model if the n100 is the best we've seen so far.
        if n100 > best_n100:
            # Create date-formatted directory if it doesn't exist
            
            save_dir = os.path.join(args.save, today)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
                
            # Get sequential model number
            existing_models = [f for f in os.listdir(save_dir) if f.endswith('.pt')]
            next_model_num = len(existing_models) + 1
            
            # Save model with sequential numbering
            model_filename = os.path.join(save_dir, f'{next_model_num}.pt')
            with open(model_filename, 'wb') as f:
                # Save the model state_dict instead of the whole model
                # This handles DataParallel models correctly
                if args.dataparallel and torch.cuda.device_count() > 1:
                    torch.save(model.module.state_dict(), f)
                else:
                    torch.save(model.state_dict(), f)
            best_n100 = n100
            print(f"Best model saved as {model_filename}")

except KeyboardInterrupt:
    print('-' * 89)
    print('Exiting from training early')

# Load the best saved model.
# Use today's model directory and the highest numbered model
model_dir = os.path.join(args.save, today)
if os.path.isdir(model_dir):
    # Find the highest numbered model
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
    if model_files:
        # Convert filenames to numbers and get the highest
        model_numbers = [int(f.split('.')[0]) for f in model_files]
        highest_model = max(model_numbers)
        model_path = os.path.join(model_dir, f"{highest_model}.pt")
        
        print(f"Loading best model from {model_path}")
        with open(model_path, 'rb') as f:
            # Load the model state dict
            state_dict = torch.load(f, map_location=device)
            if args.dataparallel and torch.cuda.device_count() > 1:
                model.module.load_state_dict(state_dict)
            else:
                model.load_state_dict(state_dict)
    else:
        print(f"No model files found in {model_dir}")
else:
    print(f"Model directory {model_dir} not found")

# Run on test data.
test_loss, n100, r20, r50, test_pop_bias_avg, test_att_rel_counts_avg, test_att_rel_pcounts_avg = evaluate(test_data_tr, test_data_te)
print('=' * 89)
print('| End of training | test loss {:4.2f} | n100 {:4.2f} | r20 {:4.2f} | '
        'r50 {:4.2f} | pop_bias {:.3f} | att_rel_counts {:.3f} | att_rel_pcounts {:.3f}'.format(
            test_loss, n100, r20, r50, test_pop_bias_avg, test_att_rel_counts_avg, test_att_rel_pcounts_avg))
print('=' * 89)