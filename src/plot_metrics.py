
import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_training_results(log_path):
    if not os.path.exists(log_path):
        print(f"❌ Error: Could not find log file at {log_path}")
        print("Please check if 'training_log.csv' exists inside your 'models' folder.")
        return

    # Load the data
    df = pd.read_csv(log_path)
    
    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: The Loss Curve (Should go DOWN)
    if 'train_loss' in df.columns:
        ax1.plot(df['epoch'], df['train_loss'], label='Train Loss', color='red', marker='o')
    if 'val_loss' in df.columns:
        ax1.plot(df['epoch'], df['val_loss'], label='Validation Loss', color='orange', marker='s')
    ax1.set_title('Model Error (Loss) Over Time')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True)
    ax1.legend()
    
    # Plot 2: The Accuracy/QWK Curve (Should go UP)
    if 'val_qwk' in df.columns:
        ax2.plot(df['epoch'], df['val_qwk'], label='Validation QWK Score', color='blue', marker='^')
        ax2.set_title('Model Accuracy (QWK) Over Time')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Score')
        ax2.grid(True)
        ax2.legend()
    else:
        # Fallback if val_qwk isn't there but another metric is
        alternative_metrics = [col for col in df.columns if col not in ['epoch', 'train_loss', 'val_loss']]
        if alternative_metrics:
            metric = alternative_metrics[0]
            ax2.plot(df['epoch'], df[metric], label=f'Validation {metric}', color='blue', marker='^')
            ax2.set_title(f'Model {metric} Over Time')
            ax2.legend()
        else:
            ax2.text(0.5, 0.5, 'No validation metrics found in CSV log yet.', 
                     horizontalalignment='center', verticalalignment='center')
        
    plt.tight_layout()
    
    # Save the plot
    save_path = 'models/training_performance_graph.png'
    plt.savefig(save_path, dpi=300)
    print(f"✅ Graph successfully saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    log_file = 'models/training_log.csv'
    plot_training_results(log_file)
