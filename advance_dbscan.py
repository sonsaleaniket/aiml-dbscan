"""
Advanced DBSCAN Implementation
=============================

This module demonstrates advanced usage of DBSCAN clustering algorithm including:
- Parameter optimization using elbow method and silhouette analysis
- Multiple distance metrics comparison
- High-dimensional data handling with PCA/t-SNE
- Advanced visualization techniques
- Performance evaluation and comparison
- Real-world dataset examples

Author: AI Assistant
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics.pairwise import pairwise_distances
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class AdvancedDBSCAN:
    """
    Advanced DBSCAN implementation with comprehensive analysis tools
    """
    
    def __init__(self, eps=None, min_samples=5, metric='euclidean'):
        """
        Initialize Advanced DBSCAN
        
        Parameters:
        -----------
        eps : float, optional
            Maximum distance between two samples for one to be considered in the neighborhood
        min_samples : int, default=5
            Minimum number of samples in a neighborhood for a core point
        metric : str, default='euclidean'
            Distance metric to use
        """
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.model = None
        self.labels_ = None
        self.core_sample_indices_ = None
        self.n_clusters_ = 0
        self.n_noise_ = 0
        
    def find_optimal_eps(self, X, k=4, plot=True):
        """
        Find optimal eps parameter using k-distance graph (elbow method)
        
        Parameters:
        -----------
        X : array-like
            Input data
        k : int, default=4
            Number of nearest neighbors to consider
        plot : bool, default=True
            Whether to plot the k-distance graph
        """
        # Calculate k-distance for each point
        nbrs = NearestNeighbors(n_neighbors=k)
        nbrs.fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        # Sort distances to the k-th nearest neighbor
        k_distances = np.sort(distances[:, k-1])
        
        if plot:
            plt.figure(figsize=(10, 6))
            plt.plot(range(len(k_distances)), k_distances)
            plt.title(f'K-Distance Graph (k={k})')
            plt.xlabel('Points sorted by distance')
            plt.ylabel(f'{k}-th nearest neighbor distance')
            plt.grid(True, alpha=0.3)
            plt.show()
        
        # Find elbow point (where the curve starts to flatten)
        # Using second derivative to find the point of maximum curvature
        if len(k_distances) > 2:
            second_derivative = np.diff(k_distances, n=2)
            elbow_idx = np.argmax(second_derivative) + 2
            optimal_eps = k_distances[elbow_idx]
        else:
            optimal_eps = k_distances[len(k_distances)//2]
        
        self.eps = optimal_eps
        print(f"Suggested optimal eps: {optimal_eps:.3f}")
        return optimal_eps
    
    def optimize_parameters(self, X, eps_range=None, min_samples_range=None, 
                          plot=True, metric='euclidean'):
        """
        Optimize DBSCAN parameters using silhouette analysis
        
        Parameters:
        -----------
        X : array-like
            Input data
        eps_range : array-like, optional
            Range of eps values to test
        min_samples_range : array-like, optional
            Range of min_samples values to test
        plot : bool, default=True
            Whether to plot optimization results
        metric : str, default='euclidean'
            Distance metric to use
        """
        if eps_range is None:
            eps_range = np.linspace(0.1, 2.0, 20)
        if min_samples_range is None:
            min_samples_range = range(2, 11)
        
        results = []
        
        for eps in eps_range:
            for min_samples in min_samples_range:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
                labels = dbscan.fit_predict(X)
                
                # Skip if no clusters found or all points are noise
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                if n_clusters < 2:
                    continue
                
                # Calculate silhouette score
                try:
                    silhouette_avg = silhouette_score(X, labels)
                    results.append({
                        'eps': eps,
                        'min_samples': min_samples,
                        'n_clusters': n_clusters,
                        'silhouette_score': silhouette_avg,
                        'n_noise': list(labels).count(-1)
                    })
                except:
                    continue
        
        results_df = pd.DataFrame(results)
        
        if plot and not results_df.empty:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Silhouette score heatmap
            pivot_table = results_df.pivot(index='min_samples', columns='eps', values='silhouette_score')
            sns.heatmap(pivot_table, annot=True, fmt='.3f', ax=axes[0,0], cmap='viridis')
            axes[0,0].set_title('Silhouette Score Heatmap')
            
            # Number of clusters heatmap
            pivot_clusters = results_df.pivot(index='min_samples', columns='eps', values='n_clusters')
            sns.heatmap(pivot_clusters, annot=True, fmt='d', ax=axes[0,1], cmap='plasma')
            axes[0,1].set_title('Number of Clusters Heatmap')
            
            # Noise points heatmap
            pivot_noise = results_df.pivot(index='min_samples', columns='eps', values='n_noise')
            sns.heatmap(pivot_noise, annot=True, fmt='d', ax=axes[1,0], cmap='Reds')
            axes[1,0].set_title('Number of Noise Points Heatmap')
            
            # Best parameters
            best_params = results_df.loc[results_df['silhouette_score'].idxmax()]
            axes[1,1].text(0.1, 0.8, f"Best Parameters:", fontsize=14, fontweight='bold')
            axes[1,1].text(0.1, 0.7, f"eps: {best_params['eps']:.3f}", fontsize=12)
            axes[1,1].text(0.1, 0.6, f"min_samples: {int(best_params['min_samples'])}", fontsize=12)
            axes[1,1].text(0.1, 0.5, f"n_clusters: {int(best_params['n_clusters'])}", fontsize=12)
            axes[1,1].text(0.1, 0.4, f"silhouette_score: {best_params['silhouette_score']:.3f}", fontsize=12)
            axes[1,1].text(0.1, 0.3, f"noise_points: {int(best_params['n_noise'])}", fontsize=12)
            axes[1,1].set_xlim(0, 1)
            axes[1,1].set_ylim(0, 1)
            axes[1,1].axis('off')
            axes[1,1].set_title('Best Parameters')
            
            plt.tight_layout()
            plt.show()
        
        if not results_df.empty:
            best_params = results_df.loc[results_df['silhouette_score'].idxmax()]
            self.eps = best_params['eps']
            self.min_samples = int(best_params['min_samples'])
            print(f"Best parameters found:")
            print(f"  eps: {self.eps:.3f}")
            print(f"  min_samples: {self.min_samples}")
            print(f"  Expected clusters: {int(best_params['n_clusters'])}")
            print(f"  Silhouette score: {best_params['silhouette_score']:.3f}")
        
        return results_df
    
    def fit(self, X):
        """
        Fit DBSCAN to the data
        
        Parameters:
        -----------
        X : array-like
            Input data
        """
        if self.eps is None:
            print("eps parameter not set. Using automatic estimation...")
            self.find_optimal_eps(X)
        
        self.model = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric=self.metric)
        self.labels_ = self.model.fit_predict(X)
        self.core_sample_indices_ = self.model.core_sample_indices_
        
        # Calculate cluster statistics
        self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        self.n_noise_ = list(self.labels_).count(-1)
        
        return self
    
    def evaluate_clustering(self, X):
        """
        Evaluate clustering quality using multiple metrics
        
        Parameters:
        -----------
        X : array-like
            Input data
        """
        if self.labels_ is None:
            raise ValueError("Model must be fitted before evaluation")
        
        # Filter out noise points for evaluation
        mask = self.labels_ != -1
        if np.sum(mask) < 2:
            print("Not enough non-noise points for evaluation")
            return {}
        
        X_filtered = X[mask]
        labels_filtered = self.labels_[mask]
        
        metrics = {}
        
        if len(set(labels_filtered)) > 1:
            metrics['silhouette_score'] = silhouette_score(X_filtered, labels_filtered)
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(X_filtered, labels_filtered)
            metrics['davies_bouldin_score'] = davies_bouldin_score(X_filtered, labels_filtered)
        
        metrics['n_clusters'] = self.n_clusters_
        metrics['n_noise'] = self.n_noise_
        metrics['noise_ratio'] = self.n_noise_ / len(self.labels_)
        
        return metrics
    
    def plot_clusters(self, X, title="DBSCAN Clustering", figsize=(12, 8)):
        """
        Plot clustering results with advanced visualization
        
        Parameters:
        -----------
        X : array-like
            Input data
        title : str, default="DBSCAN Clustering"
            Plot title
        figsize : tuple, default=(12, 8)
            Figure size
        """
        if self.labels_ is None:
            raise ValueError("Model must be fitted before plotting")
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Original data
        if X.shape[1] >= 2:
            scatter = axes[0,0].scatter(X[:, 0], X[:, 1], c=self.labels_, cmap='tab10', alpha=0.7)
            axes[0,0].set_title('DBSCAN Clusters')
            axes[0,0].set_xlabel('Feature 1')
            axes[0,0].set_ylabel('Feature 2')
            
            # Highlight core points
            if self.core_sample_indices_ is not None:
                core_points = X[self.core_sample_indices_]
                axes[0,0].scatter(core_points[:, 0], core_points[:, 1], 
                                c='red', marker='x', s=100, alpha=0.8, label='Core points')
                axes[0,0].legend()
        
        # Cluster size distribution
        unique_labels, counts = np.unique(self.labels_, return_counts=True)
        cluster_sizes = counts[unique_labels != -1]  # Exclude noise
        axes[0,1].bar(range(len(cluster_sizes)), cluster_sizes)
        axes[0,1].set_title('Cluster Size Distribution')
        axes[0,1].set_xlabel('Cluster ID')
        axes[0,1].set_ylabel('Number of Points')
        
        # Noise points ratio
        noise_ratio = self.n_noise_ / len(self.labels_)
        axes[1,0].pie([1-noise_ratio, noise_ratio], 
                     labels=['Clustered', 'Noise'], 
                     autopct='%1.1f%%', 
                     colors=['lightblue', 'red'])
        axes[1,0].set_title('Clustered vs Noise Points')
        
        # Evaluation metrics
        metrics = self.evaluate_clustering(X)
        metric_text = f"Clusters: {metrics.get('n_clusters', 0)}\n"
        metric_text += f"Noise: {metrics.get('n_noise', 0)}\n"
        metric_text += f"Noise Ratio: {metrics.get('noise_ratio', 0):.2%}\n"
        if 'silhouette_score' in metrics:
            metric_text += f"Silhouette: {metrics['silhouette_score']:.3f}\n"
        if 'calinski_harabasz_score' in metrics:
            metric_text += f"Calinski-Harabasz: {metrics['calinski_harabasz_score']:.1f}\n"
        if 'davies_bouldin_score' in metrics:
            metric_text += f"Davies-Bouldin: {metrics['davies_bouldin_score']:.3f}"
        
        axes[1,1].text(0.1, 0.5, metric_text, fontsize=12, 
                      verticalalignment='center', fontfamily='monospace')
        axes[1,1].set_xlim(0, 1)
        axes[1,1].set_ylim(0, 1)
        axes[1,1].axis('off')
        axes[1,1].set_title('Evaluation Metrics')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def compare_distance_metrics(self, X, metrics=['euclidean', 'manhattan', 'cosine', 'chebyshev']):
        """
        Compare different distance metrics for DBSCAN
        
        Parameters:
        -----------
        X : array-like
            Input data
        metrics : list, default=['euclidean', 'manhattan', 'cosine', 'chebyshev']
            List of distance metrics to compare
        """
        results = {}
        
        for metric in metrics:
            print(f"\nTesting {metric} distance metric...")
            
            # Find optimal eps for this metric
            temp_dbscan = AdvancedDBSCAN(metric=metric)
            optimal_eps = temp_dbscan.find_optimal_eps(X, plot=False)
            
            # Fit with optimal parameters
            temp_dbscan.eps = optimal_eps
            temp_dbscan.fit(X)
            
            # Evaluate
            evaluation = temp_dbscan.evaluate_clustering(X)
            results[metric] = evaluation
            
            print(f"  Clusters: {evaluation.get('n_clusters', 0)}")
            print(f"  Noise: {evaluation.get('n_noise', 0)}")
            print(f"  Silhouette: {evaluation.get('silhouette_score', 'N/A')}")
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        metrics_list = list(results.keys())
        silhouette_scores = [results[m].get('silhouette_score', 0) for m in metrics_list]
        n_clusters = [results[m].get('n_clusters', 0) for m in metrics_list]
        n_noise = [results[m].get('n_noise', 0) for m in metrics_list]
        noise_ratios = [results[m].get('noise_ratio', 0) for m in metrics_list]
        
        axes[0,0].bar(metrics_list, silhouette_scores)
        axes[0,0].set_title('Silhouette Score by Metric')
        axes[0,0].set_ylabel('Silhouette Score')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        axes[0,1].bar(metrics_list, n_clusters)
        axes[0,1].set_title('Number of Clusters by Metric')
        axes[0,1].set_ylabel('Number of Clusters')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        axes[1,0].bar(metrics_list, n_noise)
        axes[1,0].set_title('Number of Noise Points by Metric')
        axes[1,0].set_ylabel('Number of Noise Points')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        axes[1,1].bar(metrics_list, noise_ratios)
        axes[1,1].set_title('Noise Ratio by Metric')
        axes[1,1].set_ylabel('Noise Ratio')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        return results


def demonstrate_advanced_dbscan():
    """
    Demonstrate advanced DBSCAN usage with various datasets and techniques
    """
    print("=" * 60)
    print("ADVANCED DBSCAN DEMONSTRATION")
    print("=" * 60)
    
    # 1. Generate synthetic datasets
    print("\n1. Generating synthetic datasets...")
    
    # Dataset 1: Blobs with noise
    X1, y1 = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=42)
    X1 = np.vstack([X1, np.random.uniform(-10, 10, (50, 2))])  # Add noise
    
    # Dataset 2: Circles
    X2, y2 = make_circles(n_samples=300, noise=0.1, factor=0.3, random_state=42)
    
    # Dataset 3: Moons
    X3, y3 = make_moons(n_samples=300, noise=0.1, random_state=42)
    
    # Dataset 4: High-dimensional data
    X4, y4 = make_blobs(n_samples=500, centers=5, n_features=10, cluster_std=1.0, random_state=42)
    
    datasets = {
        'Blobs with Noise': X1,
        'Circles': X2,
        'Moons': X3,
        'High-dimensional (10D)': X4
    }
    
    # 2. Demonstrate parameter optimization
    print("\n2. Parameter optimization demonstration...")
    
    for name, X in datasets.items():
        print(f"\n--- {name} ---")
        
        # Scale the data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Create Advanced DBSCAN instance
        adv_dbscan = AdvancedDBSCAN()
        
        # Find optimal eps
        optimal_eps = adv_dbscan.find_optimal_eps(X_scaled, k=4, plot=False)
        
        # Optimize parameters
        print("Optimizing parameters...")
        results_df = adv_dbscan.optimize_parameters(X_scaled, plot=False)
        
        # Fit with best parameters
        adv_dbscan.fit(X_scaled)
        
        # Evaluate and plot
        metrics = adv_dbscan.evaluate_clustering(X_scaled)
        print(f"Final results:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value}")
        
        # Plot results (only for 2D datasets)
        if X.shape[1] == 2:
            adv_dbscan.plot_clusters(X_scaled, title=f"DBSCAN - {name}")
    
    # 3. Distance metrics comparison
    print("\n3. Distance metrics comparison...")
    
    # Use the blobs dataset for comparison
    X = datasets['Blobs with Noise']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    adv_dbscan = AdvancedDBSCAN()
    adv_dbscan.compare_distance_metrics(X_scaled)
    
    # 4. High-dimensional data handling
    print("\n4. High-dimensional data handling with dimensionality reduction...")
    
    X_high = datasets['High-dimensional (10D)']
    scaler = StandardScaler()
    X_high_scaled = scaler.fit_transform(X_high)
    
    # PCA reduction
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_high_scaled)
    
    # t-SNE reduction
    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(X_high_scaled)
    
    # Apply DBSCAN on reduced data
    adv_dbscan_pca = AdvancedDBSCAN()
    adv_dbscan_pca.find_optimal_eps(X_pca, plot=False)
    adv_dbscan_pca.fit(X_pca)
    
    adv_dbscan_tsne = AdvancedDBSCAN()
    adv_dbscan_tsne.find_optimal_eps(X_tsne, plot=False)
    adv_dbscan_tsne.fit(X_tsne)
    
    # Compare results
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Original high-dimensional data (first 2 components)
    axes[0].scatter(X_high_scaled[:, 0], X_high_scaled[:, 1], c=y4, cmap='tab10', alpha=0.7)
    axes[0].set_title('Original Data (First 2 Components)')
    axes[0].set_xlabel('Component 1')
    axes[0].set_ylabel('Component 2')
    
    # PCA reduced data
    axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=adv_dbscan_pca.labels_, cmap='tab10', alpha=0.7)
    axes[1].set_title(f'PCA + DBSCAN\nClusters: {adv_dbscan_pca.n_clusters_}')
    axes[1].set_xlabel('PC1')
    axes[1].set_ylabel('PC2')
    
    # t-SNE reduced data
    axes[2].scatter(X_tsne[:, 0], X_tsne[:, 1], c=adv_dbscan_tsne.labels_, cmap='tab10', alpha=0.7)
    axes[2].set_title(f't-SNE + DBSCAN\nClusters: {adv_dbscan_tsne.n_clusters_}')
    axes[2].set_xlabel('t-SNE 1')
    axes[2].set_ylabel('t-SNE 2')
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETED")
    print("=" * 60)


def real_world_example():
    """
    Demonstrate DBSCAN on a real-world style dataset
    """
    print("\n" + "=" * 60)
    print("REAL-WORLD EXAMPLE: Customer Segmentation")
    print("=" * 60)
    
    # Generate realistic customer data
    np.random.seed(42)
    n_customers = 1000
    
    # Create customer segments
    # Segment 1: High income, high spending
    high_income_high_spending = np.random.multivariate_normal(
        [80, 80], [[15, 5], [5, 15]], 200
    )
    
    # Segment 2: High income, low spending
    high_income_low_spending = np.random.multivariate_normal(
        [85, 20], [[10, -2], [-2, 8]], 150
    )
    
    # Segment 3: Low income, high spending
    low_income_high_spending = np.random.multivariate_normal(
        [25, 75], [[8, 3], [3, 12]], 180
    )
    
    # Segment 4: Low income, low spending
    low_income_low_spending = np.random.multivariate_normal(
        [30, 25], [[12, 2], [2, 10]], 200
    )
    
    # Segment 5: Medium income, medium spending
    medium_income_medium_spending = np.random.multivariate_normal(
        [50, 50], [[20, 8], [8, 20]], 250
    )
    
    # Combine all segments
    customer_data = np.vstack([
        high_income_high_spending,
        high_income_low_spending,
        low_income_high_spending,
        low_income_low_spending,
        medium_income_medium_spending
    ])
    
    # Add some noise/outliers
    noise = np.random.uniform(0, 100, (20, 2))
    customer_data = np.vstack([customer_data, noise])
    
    # Create DataFrame
    df = pd.DataFrame(customer_data, columns=['Annual_Income', 'Spending_Score'])
    df['Customer_ID'] = range(len(df))
    
    print(f"Generated customer dataset with {len(df)} customers")
    print(f"Features: {list(df.columns)}")
    print(f"\nDataset statistics:")
    print(df.describe())
    
    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[['Annual_Income', 'Spending_Score']])
    
    # Apply advanced DBSCAN
    adv_dbscan = AdvancedDBSCAN()
    
    # Find optimal parameters
    print("\nFinding optimal parameters...")
    optimal_eps = adv_dbscan.find_optimal_eps(X_scaled, k=4, plot=True)
    
    # Optimize parameters
    print("\nOptimizing parameters...")
    results_df = adv_dbscan.optimize_parameters(X_scaled, plot=True)
    
    # Fit the model
    adv_dbscan.fit(X_scaled)
    
    # Add cluster labels to dataframe
    df['Cluster'] = adv_dbscan.labels_
    df['Is_Noise'] = df['Cluster'] == -1
    
    # Display results
    print(f"\nClustering Results:")
    print(f"Number of clusters: {adv_dbscan.n_clusters_}")
    print(f"Number of noise points: {adv_dbscan.n_noise_}")
    print(f"Noise ratio: {adv_dbscan.n_noise_ / len(df):.2%}")
    
    # Cluster analysis
    print(f"\nCluster Analysis:")
    cluster_summary = df.groupby('Cluster').agg({
        'Annual_Income': ['count', 'mean', 'std'],
        'Spending_Score': ['mean', 'std']
    }).round(2)
    
    print(cluster_summary)
    
    # Plot results
    adv_dbscan.plot_clusters(X_scaled, title="Customer Segmentation with DBSCAN")
    
    # Business insights
    print(f"\nBusiness Insights:")
    for cluster_id in sorted(df['Cluster'].unique()):
        if cluster_id == -1:
            continue
        cluster_data = df[df['Cluster'] == cluster_id]
        avg_income = cluster_data['Annual_Income'].mean()
        avg_spending = cluster_data['Spending_Score'].mean()
        size = len(cluster_data)
        
        print(f"\nCluster {cluster_id} ({size} customers):")
        print(f"  Average Income: ${avg_income:.0f}k")
        print(f"  Average Spending Score: {avg_spending:.0f}")
        
        if avg_income > 60 and avg_spending > 60:
            print(f"  Profile: High-value customers")
        elif avg_income > 60 and avg_spending < 40:
            print(f"  Profile: Conservative high-income customers")
        elif avg_income < 40 and avg_spending > 60:
            print(f"  Profile: High-spending budget-conscious customers")
        elif avg_income < 40 and avg_spending < 40:
            print(f"  Profile: Budget-conscious customers")
        else:
            print(f"  Profile: Moderate customers")
    
    return df, adv_dbscan


if __name__ == "__main__":
    # Run demonstrations
    demonstrate_advanced_dbscan()
    real_world_example()
    
    print("\n" + "=" * 60)
    print("All demonstrations completed!")
    print("=" * 60)
