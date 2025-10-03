#!/usr/bin/env python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
import data
import argparse

def plot_long_tail(item_counts, save_path=None, log_scale=True, percentile_lines=True):
    """
    Generate a long-tail distribution plot of item interactions.
    
    Args:
        item_counts: Array of item interaction counts
        save_path: Path to save the plot image
        log_scale: Whether to use log scale for y-axis
        percentile_lines: Whether to show percentile lines
    """
    # Sort item counts in descending order
    sorted_counts = np.sort(item_counts)[::-1]
    
    # Create figure with two subplots (distribution and cumulative)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    # Plot 1: Long-tail distribution
    x = np.arange(1, len(sorted_counts) + 1)
    ax1.plot(x, sorted_counts, 'b-', linewidth=1.5)
    ax1.set_title('Long-Tail Distribution of Item Interactions', fontsize=16)
    ax1.set_xlabel('Items (Ranked by Popularity)', fontsize=12)
    ax1.set_ylabel('Number of Interactions', fontsize=12)
    
    if log_scale:
        ax1.set_yscale('log')
        ax1.set_title('Long-Tail Distribution of Item Interactions (Log Scale)', fontsize=16)
    
    # Add grid for better readability
    ax1.grid(True, alpha=0.3)
    
    # Calculate some statistics
    total_interactions = np.sum(sorted_counts)
    mean_interactions = np.mean(sorted_counts)
    median_interactions = np.median(sorted_counts)
    
    # Calculate percentiles for the head, middle, and tail
    percentiles = np.percentile(sorted_counts, [75, 90, 95, 99])
    
    # Annotate the plot with statistics
    stats_text = (
        f"Total Items: {len(sorted_counts)}\n"
        f"Total Interactions: {total_interactions:,}\n"
        f"Mean Interactions: {mean_interactions:.2f}\n"
        f"Median Interactions: {median_interactions:.2f}\n"
        f"75th Percentile: {percentiles[0]:.2f}\n"
        f"90th Percentile: {percentiles[1]:.2f}\n"
        f"95th Percentile: {percentiles[2]:.2f}\n"
        f"99th Percentile: {percentiles[3]:.2f}"
    )
    
    # Add text box with statistics
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    # Add percentile lines
    if percentile_lines:
        # Calculate item indices at percentiles
        n_items = len(sorted_counts)
        head_idx = int(0.2 * n_items)  # top 20%
        middle_idx = int(0.5 * n_items)  # middle 30%
        
        # Draw vertical lines
        ax1.axvline(x=head_idx, color='r', linestyle='--', alpha=0.7, label='Top 20% (Head)')
        ax1.axvline(x=middle_idx, color='g', linestyle='--', alpha=0.7, label='Middle 30% (Middle)')
        
        # Add text annotations
        ax1.text(head_idx/2, sorted_counts.max()/2, "Head\n(20%)", 
                 horizontalalignment='center', color='r')
        ax1.text(head_idx + (middle_idx-head_idx)/2, sorted_counts.max()/4, 
                 "Middle\n(30%)", horizontalalignment='center', color='g')
        ax1.text(middle_idx + (n_items-middle_idx)/2, sorted_counts.max()/8, 
                 "Tail\n(50%)", horizontalalignment='center', color='orange')
    
    # Plot 2: Cumulative distribution
    cumulative_pct = np.cumsum(sorted_counts) / total_interactions * 100
    ax2.plot(x, cumulative_pct, 'g-', linewidth=1.5)
    ax2.set_title('Cumulative Distribution of Interactions', fontsize=16)
    ax2.set_xlabel('Items (Ranked by Popularity)', fontsize=12)
    ax2.set_ylabel('Cumulative % of Interactions', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Mark interesting points on cumulative plot (e.g., how many items account for 80% of interactions)
    pct80_idx = np.searchsorted(cumulative_pct, 80)
    ax2.axhline(y=80, color='r', linestyle='--', alpha=0.7)
    ax2.axvline(x=pct80_idx, color='r', linestyle='--', alpha=0.7)
    ax2.text(pct80_idx + 0.01 * n_items, 82, 
             f"{pct80_idx} items ({pct80_idx/n_items*100:.1f}%) account for 80% of interactions",
             color='r')
    
    # Pareto principle line (20% of items)
    pareto_idx = int(0.2 * n_items)
    pareto_pct = cumulative_pct[pareto_idx]
    ax2.axhline(y=pareto_pct, color='b', linestyle='--', alpha=0.7)
    ax2.axvline(x=pareto_idx, color='b', linestyle='--', alpha=0.7)
    ax2.text(pareto_idx + 0.01 * n_items, pareto_pct + 2, 
             f"Top 20% of items account for {pareto_pct:.1f}% of interactions",
             color='b')
    
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='Generate Long-Tail Distribution Plot')
    parser.add_argument('--data', type=str, default='data',
                        help='Path to data directory')
    parser.add_argument('--save', type=str, default='pics/long_tail.png',
                        help='Path to save the plot')
    parser.add_argument('--log', action='store_true',
                        help='Use log scale for y-axis')
    args = parser.parse_args()
    
    # Create save directory if it doesn't exist
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    
    # Load data
    print("Loading data...")
    loader = data.DataLoader(args.data)
    train_data = loader.load_data('train')
    
    # Calculate item interaction counts
    print("Calculating item interaction counts...")
    item_counts = np.array(train_data.sum(axis=0)).flatten()
    
    # Generate long-tail plot
    print(f"Generating plot with {len(item_counts)} items...")
    plot_long_tail(item_counts, save_path=args.save, log_scale=args.log)
    
    # Print some statistics
    print(f"Total items: {len(item_counts)}")
    print(f"Total interactions: {np.sum(item_counts):,}")
    print(f"Mean interactions per item: {np.mean(item_counts):.2f}")
    print(f"Median interactions per item: {np.median(item_counts):.2f}")
    
    # Calculate and print the Gini coefficient (measure of inequality)
    sorted_counts = np.sort(item_counts)
    n = len(sorted_counts)
    index = np.arange(1, n+1)
    gini = (2 * np.sum(index * sorted_counts) / (n * np.sum(sorted_counts))) - (n + 1) / n
    print(f"Gini coefficient (inequality measure, 0=equal, 1=unequal): {gini:.4f}")

if __name__ == "__main__":
    main()