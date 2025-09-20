# DBSCAN Clustering Project

A comprehensive implementation of DBSCAN (Density-Based Spatial Clustering of Applications with Noise) clustering algorithm with both basic and advanced usage examples.

## 📁 Project Structure

```
aiml_dbscan/
├── dbscan.py                 # Basic DBSCAN implementation
├── advance_dbscan.py         # Advanced DBSCAN with optimization
├── demo_advanced_dbscan.py   # Interactive demo script
├── requirements.txt          # Project dependencies
└── README.md                # This file
```

## 🚀 Quick Start

### Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

### Basic Usage

Run the basic DBSCAN example:

```bash
python dbscan.py
```

### Advanced Usage

Run the interactive demo:

```bash
python demo_advanced_dbscan.py
```

## 📊 Features

### Basic Implementation (`dbscan.py`)
- Simple DBSCAN clustering on customer data
- Data normalization with StandardScaler
- Basic visualization with matplotlib
- Parameter tuning demonstration (eps values)

### Advanced Implementation (`advance_dbscan.py`)
- **Parameter Optimization**
  - Automatic eps parameter estimation using k-distance graphs
  - Grid search optimization with silhouette analysis
  - Visual parameter performance heatmaps

- **Multiple Distance Metrics**
  - Euclidean, Manhattan, Cosine, Chebyshev distances
  - Side-by-side performance comparison
  - Metric-specific optimization

- **High-Dimensional Data Support**
  - PCA (Principal Component Analysis) integration
  - t-SNE (t-Distributed Stochastic Neighbor Embedding)
  - Dimensionality reduction before clustering

- **Advanced Visualization**
  - Multi-panel cluster analysis plots
  - Core point highlighting
  - Cluster size distribution
  - Noise point analysis
  - Evaluation metrics display

- **Comprehensive Evaluation**
  - Silhouette Score
  - Calinski-Harabasz Index
  - Davies-Bouldin Index
  - Noise point analysis

- **Real-World Examples**
  - Customer segmentation
  - Business insights generation
  - Cluster profiling

## 🔧 AdvancedDBSCAN Class API

### Initialization
```python
from advance_dbscan import AdvancedDBSCAN

# Basic initialization
adv_dbscan = AdvancedDBSCAN()

# With parameters
adv_dbscan = AdvancedDBSCAN(eps=0.5, min_samples=5, metric='euclidean')
```

### Key Methods

#### Parameter Optimization
```python
# Find optimal eps using k-distance graph
optimal_eps = adv_dbscan.find_optimal_eps(X, k=4, plot=True)

# Optimize both eps and min_samples
results_df = adv_dbscan.optimize_parameters(X, plot=True)
```

#### Clustering
```python
# Fit the model
adv_dbscan.fit(X)

# Get cluster labels
labels = adv_dbscan.labels_

# Evaluate clustering quality
metrics = adv_dbscan.evaluate_clustering(X)
```

#### Visualization
```python
# Plot clustering results
adv_dbscan.plot_clusters(X, title="My Clustering Results")
```

#### Distance Metrics Comparison
```python
# Compare different distance metrics
results = adv_dbscan.compare_distance_metrics(X, 
    metrics=['euclidean', 'manhattan', 'cosine', 'chebyshev'])
```

## 📈 Example Results

### Basic DBSCAN
- Clusters customers based on income and spending score
- Identifies outliers automatically
- Demonstrates parameter sensitivity

### Advanced DBSCAN
- **Parameter Optimization**: Automatically finds best eps and min_samples
- **Multiple Datasets**: Works with blobs, circles, moons, and high-dimensional data
- **Distance Metrics**: Compares performance across different metrics
- **Real-World Application**: Customer segmentation with business insights

## 🎯 Use Cases

### 1. Customer Segmentation
- Group customers based on purchasing behavior
- Identify high-value customer segments
- Detect outliers and anomalies

### 2. Anomaly Detection
- Find unusual patterns in data
- Identify outliers in datasets
- Quality control applications

### 3. Image Segmentation
- Cluster pixels in images
- Identify regions of interest
- Computer vision applications

### 4. Social Network Analysis
- Identify communities in networks
- Find influential nodes
- Network structure analysis

## 📊 Evaluation Metrics

The advanced implementation provides comprehensive evaluation:

- **Silhouette Score**: Measures how similar an object is to its own cluster vs other clusters
- **Calinski-Harabasz Index**: Ratio of between-cluster to within-cluster dispersion
- **Davies-Bouldin Index**: Average similarity ratio of clusters
- **Noise Ratio**: Percentage of points classified as noise

## 🔍 Parameter Tuning Guide

### eps (ε)
- **Low values (0.1-0.3)**: More sensitive, smaller clusters, more noise
- **High values (0.5-2.0)**: Less sensitive, larger clusters, less noise
- **Use k-distance graph**: Find the "elbow" point for optimal value

### min_samples
- **Low values (2-5)**: More clusters, less noise
- **High values (5-20)**: Fewer clusters, more noise
- **Rule of thumb**: Use 2 × number of dimensions

### Distance Metrics
- **Euclidean**: Good for continuous numerical data
- **Manhattan**: Good for high-dimensional data
- **Cosine**: Good for text data and when magnitude doesn't matter
- **Chebyshev**: Good for categorical data

## 🛠️ Dependencies

- `pandas` - Data manipulation
- `matplotlib` - Basic plotting
- `scikit-learn` - Machine learning algorithms
- `seaborn` - Statistical visualization
- `numpy` - Numerical computing

## 📚 Learning Resources

### DBSCAN Algorithm
- [DBSCAN Wikipedia](https://en.wikipedia.org/wiki/DBSCAN)
- [Scikit-learn DBSCAN Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)

### Clustering Evaluation
- [Silhouette Analysis](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html)
- [Clustering Performance Evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)

## 🤝 Contributing

Feel free to contribute to this project by:
- Adding new distance metrics
- Implementing additional evaluation methods
- Creating more visualization options
- Adding new real-world examples

## 📄 License

This project is open source and available under the MIT License.

## 🎓 Educational Purpose

This project is designed for educational purposes to demonstrate:
- Basic and advanced DBSCAN implementations
- Parameter optimization techniques
- Clustering evaluation methods
- Real-world data science workflows

## 📞 Support

If you have questions or need help with the implementation, please:
1. Check the code comments and docstrings
2. Run the demo scripts to see examples
3. Refer to the scikit-learn documentation for DBSCAN details

---

**Happy Clustering! 🎯**
