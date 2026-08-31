# K-Means Customer Segmentation

## Project Overview

This project uses **K-Means Clustering**, an unsupervised machine learning algorithm, to segment customers based on their annual income and spending score.

The objective is to identify groups of customers with similar purchasing characteristics and derive useful business insights from the segments.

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
* Cluster summary
* `customers_clustered.csv`

## Key Learning

This project demonstrates how **unsupervised machine learning** can be used to discover patterns in customer data without predefined labels.

The segmentation can help businesses understand customer behavior and design targeted marketing strategies.
