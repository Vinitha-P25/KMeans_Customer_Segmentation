# K-Means Customer Segmentation

## Project Overview

This project uses **K-Means Clustering**, an unsupervised machine learning algorithm, to segment customers based on their annual income and spending score.

The objective is to identify groups of customers with similar purchasing characteristics and derive useful business insights from the segments.

The project also demonstrates **feature scaling, the Elbow Method, PCA dimensionality reduction, visualization, and IQR-based outlier detection**.

## Dataset

The dataset contains the following columns:

* `Customer_ID` — Unique customer identifier
* `Annual_Income` — Customer annual income
* `Spending_Score` — Customer spending score

## Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-learn

## Machine Learning Approach

The project follows these steps:

1. Load the customer dataset
2. Select relevant features
3. Standardize the features using `StandardScaler`
4. Use the Elbow Method to evaluate different values of K
5. Apply K-Means Clustering
6. Assign customers to clusters
7. Analyze each customer segment
8. Visualize the customer segments
9. Save the clustered dataset
10. Apply PCA for principal component transformation and visualization
11. Detect potential outliers using the IQR method

## Feature Scaling

`StandardScaler` is used to standardize the numerical features before applying K-Means.

This helps prevent features with larger numerical ranges from having an excessive influence on the clustering process.

## Elbow Method

The Elbow Method was used to compare the inertia values for different numbers of clusters.

For this small dataset, the largest improvement occurs when moving from **K = 1 to K = 2**. Therefore, K = 2 was selected for the final model.

## Customer Segments

The final model produced two customer segments:

| Cluster | Customers | Average Income | Average Spending Score | Segment              |
| ------- | --------: | -------------: | ---------------------: | -------------------- |
| 0       |         5 |           25.0 |                   25.0 | Budget Customers     |
| 1       |         5 |           61.2 |                   65.0 | High-Value Customers |

### Budget Customers

These customers have relatively lower income and lower spending scores.

Possible business strategies:

* Affordable products
* Discounts
* Value-for-money offers
* Entry-level products

### High-Value Customers

These customers have relatively higher income and higher spending scores.

Possible business strategies:

* Premium products
* Loyalty programs
* Personalized offers
* Exclusive promotions

## PCA — Dimensionality Reduction

Principal Component Analysis (PCA) was applied to the scaled customer features.

```python
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

PCA transforms the original features into principal components that represent the main directions of variation in the data.

The project also visualizes the K-Means clusters using the PCA-transformed data.

For this dataset, two original features are used and two principal components are created, so the PCA step demonstrates the transformation and visualization process rather than reducing the number of dimensions.

## Outlier Detection Using IQR

Potential outliers were detected using the **Interquartile Range (IQR)** method for:

* `Annual_Income`
* `Spending_Score`

The IQR is calculated as:

```text
IQR = Q3 - Q1
```

The outlier boundaries are:

```text
Lower Bound = Q1 - 1.5 × IQR
Upper Bound = Q3 + 1.5 × IQR
```

Values outside these boundaries are identified as potential outliers.

For this dataset, no potential outliers were detected in either feature.

## Project Structure

```text
KMeans_Customer_Segmentation/

│
├── data/
│   ├── customers.csv
│   └── customers_clustered.csv
│
├── kmeans_clustering.py
├── requirements.txt
└── README.md
```

## How to Run

Create and activate a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\activate
```

Install the required libraries:

```powershell
pip install -r requirements.txt
```

Run the project:

```powershell
python kmeans_clustering.py
```

The program generates:

* Elbow Method visualization
* Customer segmentation visualization
* PCA visualization
* Cluster summary
* Outlier detection results
* `customers_clustered.csv`

## Key Learning

This project demonstrates how **unsupervised machine learning** can be used to discover patterns in customer data without predefined labels.

The project covers:

* K-Means Clustering
* Feature Scaling
* Elbow Method
* Customer Segmentation
* PCA
* Data Visualization
* IQR-based Outlier Detection
* Business interpretation of clusters

The segmentation can help businesses understand customer behavior and design targeted marketing strategies.
