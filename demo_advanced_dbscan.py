"""
Demo script for Advanced DBSCAN
==============================

This script demonstrates how to use the AdvancedDBSCAN class
with different datasets and configurations.

Run this script to see the advanced DBSCAN features in action.
"""

from advance_dbscan import AdvancedDBSCAN, demonstrate_advanced_dbscan, real_world_example
import numpy as np
import matplotlib.pyplot as plt

def quick_demo():
    """
    Quick demonstration of Advanced DBSCAN features
    """
    print("Quick Advanced DBSCAN Demo")
    print("=" * 40)
    
    # Generate sample data
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=200, centers=3, cluster_std=0.8, random_state=42)
    
    # Add some noise
    noise = np.random.uniform(-5, 5, (20, 2))
    X = np.vstack([X, noise])
    
    print(f"Generated dataset with {len(X)} points")
    
    # Create Advanced DBSCAN instance
    adv_dbscan = AdvancedDBSCAN()
    
    # Find optimal eps parameter
    print("\nFinding optimal eps parameter...")
    optimal_eps = adv_dbscan.find_optimal_eps(X, k=4, plot=True)
    
    # Optimize parameters
    print("\nOptimizing parameters...")
    results_df = adv_dbscan.optimize_parameters(X, plot=True)
    
    # Fit the model
    adv_dbscan.fit(X)
    
    # Evaluate clustering
    metrics = adv_dbscan.evaluate_clustering(X)
    print(f"\nClustering Results:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value}")
    
    # Plot results
    adv_dbscan.plot_clusters(X, title="Quick Demo - Advanced DBSCAN")
    
    return adv_dbscan

if __name__ == "__main__":
    print("Choose a demo option:")
    print("1. Quick demo (simple dataset)")
    print("2. Full demonstration (multiple datasets)")
    print("3. Real-world example (customer segmentation)")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == "1":
        quick_demo()
    elif choice == "2":
        demonstrate_advanced_dbscan()
    elif choice == "3":
        real_world_example()
    else:
        print("Invalid choice. Running quick demo...")
        quick_demo()
    
    print("\nDemo completed!")
