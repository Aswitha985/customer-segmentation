# Customer Segmentation using Clustering

A Python unsupervised machine learning project using **Pandas**, **Matplotlib**, **Seaborn**, and **Scikit-learn (`KMeans`)** to segment customers by annual income, spending score, and monthly visit frequency for personalized marketing.

## Project Structure

```text
customer-segmentation/
├── data/
│   └── customers.csv              # 160 customer records (income, spending, visits, age)
├── models/
│   └── kmeans_segmentation.pkl    # Saved K-Means model & StandardScaler
├── outputs/
│   ├── segmented_customers.csv    # Customers labeled with their predicted segment
│   ├── elbow_curve.png            # Elbow inertia & silhouette score plot
│   ├── customer_segments.png      # Income vs. Spending Score visual clusters
│   └── segment_profiles.png       # Average behavior comparison by segment
├── src/
│   ├── __init__.py
│   └── customer_segmentation.py   # Data loading, K-Means clustering, plotting, inference
├── tests/
│   └── test_segmentation.py       # Unit tests
├── run_segmentation.py            # CLI script to train, segment, and generate plots
├── predict_segment.py             # CLI script to classify a new customer
├── requirements.txt
└── README.md
```

## Usage

### 1. Run Clustering & Generate Plots
```powershell
cd C:\Users\Admin\Desktop\customer-segmentation
& "C:\Users\Admin\anaconda3\python.exe" run_segmentation.py
```

### 2. Predict Segment for a New Customer
```powershell
& "C:\Users\Admin\anaconda3\python.exe" predict_segment.py --income 95 --spending 85 --visits 14
```
Or interactive prompt mode:
```powershell
& "C:\Users\Admin\anaconda3\python.exe" predict_segment.py
```

### 3. Run Unit Tests
```powershell
& "C:\Users\Admin\anaconda3\python.exe" -m unittest discover -s tests -v
```
