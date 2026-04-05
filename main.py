"""
PATTERN RECOGNITION PROJECT - FACIAL RECOGNITION SYSTEM
Student: [SEBIA KODS]
Dataset: Face Recognition Dataset
"""

#%% Step 1: Data Preprocessing
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
os.makedirs("results", exist_ok=True)

DATASET_PATH = "dataset2"
IMAGE_SIZE = (64, 64)
X = []
y = []
person_names = []

print("PATTERN RECOGNITION PROJECT - FACIAL RECOGNITION")
print("\n[1] Loading and preprocessing dataset...")

#%% Check if dataset exists
if not os.path.exists(DATASET_PATH):
    print(f"ERROR: Dataset path '{DATASET_PATH}' does not exist!")
    print("Please ensure the dataset folder is in the correct location.")
    exit(1)

folders = sorted([f for f in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, f))])

if len(folders) == 0:
    print(f"ERROR: No subfolders found in '{DATASET_PATH}'!")
    print("Dataset should have subfolders for each person.")
    exit(1)

for label, folder in enumerate(folders):
    folder_path = os.path.join(DATASET_PATH, folder)
    person_names.append(folder)
    
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".pgm", ".jpg", ".png", ".jpeg"))]
    
    if len(image_files) == 0:
        print(f"  Warning: No images found in {folder}")
        continue
    
    for file in image_files:
        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is not None:
            # Resize and normalize
            img = cv2.resize(img, IMAGE_SIZE)
            img = img / 255.0
            X.append(img)
            y.append(label)
        else:
            print(f"  Warning: Could not read {file}")

if len(X) == 0:
    print("ERROR: No images were loaded!")
    exit(1)
X = np.array(X)
y = np.array(y)
X_flat = X.reshape(X.shape[0], -1)# Reshape for PCA
# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_flat, y, test_size=0.2, random_state=42, stratify=y)

print(" Dataset loaded successfully")
print(f"  Total images: {len(X)}")
print(f"  Number of persons: {len(person_names)}")
print(f"  Training images: {len(X_train)}")
print(f"  Testing images: {len(X_test)}")
print(f"  Image shape: {IMAGE_SIZE}")




#%% Step 2: Feature Extraction (PCA – Eigenfaces)
print("\n[2] Extracting features using PCA ")

from sklearn.decomposition import PCA

def extract_features_pca(X_train, X_test, n_components=100):
    if isinstance(n_components, float) and 0 < n_components < 1:
        pca = PCA(n_components=n_components, whiten=True, random_state=42)
    else:
        # Ensure n_components doesn't exceed min(n_samples, n_features)
        max_components = min(X_train.shape[0], X_train.shape[1])
        if n_components > max_components:
            n_components = max_components
            print(f"  Adjusted n_components to {n_components} (max available)")
        
        pca = PCA(n_components=n_components, whiten=True, svd_solver='auto', random_state=42)
    
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    print(f"  Original dimension: {X_train.shape[1]}")
    print(f"  Reduced dimension: {pca.n_components_}")
    print(f"  Variance explained: {np.sum(pca.explained_variance_ratio_):.3f}")
    
    return X_train_pca, X_test_pca, pca

# Extract PCA features - using 0.95 to keep 95% variance
X_train_pca, X_test_pca, pca = extract_features_pca(X_train, X_test, n_components=0.95)

# Visualize Eigenfaces
def visualize_eigenfaces(pca, image_shape=IMAGE_SIZE, n_eigenfaces=5):
    plt.figure(figsize=(15, 5))   
    # Mean face
    plt.subplot(1, n_eigenfaces + 1, 1)
    mean_face = pca.mean_.reshape(image_shape)
    plt.imshow(mean_face, cmap='gray')
    plt.title("Mean Face\n(μ vector)")
    plt.axis('off')
    
    # Eigenfaces
    for i in range(min(n_eigenfaces, pca.n_components_)):
        plt.subplot(1, n_eigenfaces + 1, i + 2)
        eigenface = pca.components_[i].reshape(image_shape)
        plt.imshow(eigenface, cmap='gray')
        plt.title(f"Eigenface {i+1}\n(φ_{i+1})")
        plt.axis('off')
    
    plt.suptitle("PCA Eigenfaces")
    plt.tight_layout()
    plt.show()

visualize_eigenfaces(pca)

# Plot variance explained
def plot_variance_explained(pca):
    """Plot cumulative variance explained by PCA components"""
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'b-', linewidth=2)
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Variance Explained')
    plt.title('PCA Variance Explained (Dimensionality Reduction)')
    plt.grid(True, alpha=0.3)
    
    # Mark 95% variance
    n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
    plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.5)
    plt.axvline(x=n_components_95, color='r', linestyle='--', alpha=0.5)
    plt.plot(n_components_95, 0.95, 'ro')
    plt.text(n_components_95 + 2, 0.93, f'{n_components_95} components\n(95% variance)', color='red')
    
    plt.tight_layout()
    plt.show()

plot_variance_explained(pca)



#%% Step 3: Model Implementation
print("\n[3] Training Pattern Recognition Models...")
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# 3.1 Custom Bayesian Classifier (Chapter 2 & 3 Implementation)
print("\n[3.1] Custom Bayesian Classifier")

class CustomBayesianClassifier:
    def __init__(self):
        self.means = {}
        self.variances = {}
        self.priors = {}
        self.classes_ = None   #labels
    def fit(self, X, y):
        """Estimate parameters for each class (MLE)"""
        self.classes_ = np.unique(y)        
        for c in self.classes_:
            X_c = X[y == c]                   
            self.means[c] = np.mean(X_c, axis=0) # Mean vector              
            self.variances[c] = np.var(X_c, axis=0) + 1e-9  # Variance (diagonal covariance matrix)            
            self.priors[c] = len(X_c) / len(X)# Prior probability      
        return self
    
    def _gaussian_pdf(self, x, mean, var):
        """Compute Gaussian PDF """
        # Using log to avoid underflow
        exponent = -0.5 * np.sum((x - mean)**2 / var)
        norm = -0.5 * np.sum(np.log(2 * np.pi * var))
        return norm + exponent #log likelihood
    
    def predict(self, X):
        """Apply Bayes decision rule """
        predictions = []
        for x in X:
            log_posteriors = []
            for c in self.classes_:
                # Log posterior = log_likelihood + log_prior
                log_likelihood = self._gaussian_pdf(x, self.means[c], self.variances[c])
                log_posterior = log_likelihood + np.log(self.priors[c])
                log_posteriors.append(log_posterior)            
            # Choose class with maximum posterior
            predictions.append(self.classes_[np.argmax(log_posteriors)])       
        return np.array(predictions)
    
    def predict_proba(self, X):
        """Return posterior probabilities"""
        probas = []
        for x in X: #for all sampels
            posteriors = []
            for c in self.classes_:
                #posterior = likelihood + prior
                likelihood = np.exp(self._gaussian_pdf(x, self.means[c], self.variances[c]))
                posterior = likelihood * self.priors[c]
                posteriors.append(posterior)         
            # Normalize
            posteriors = np.array(posteriors)
            posteriors /= posteriors.sum()
            probas.append(posteriors)       
        return np.array(probas)

# Train custom Bayesian classifier
custom_bayes = CustomBayesianClassifier()
custom_bayes.fit(X_train_pca, y_train)
y_pred_custom = custom_bayes.predict(X_test_pca)

# 3.2 Scikit-learn Bayesian Classifier
print("\n[3.2] Scikit-learn Gaussian Naive Bayes")
bayes = GaussianNB()
bayes.fit(X_train_pca, y_train)
y_pred_bayes = bayes.predict(X_test_pca)

# 3.3 Neural Network (MLP) 
print("\n[3.3] Neural Network MLP")
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='logistic',  # Sigmoid activation
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    verbose=False
)
mlp.fit(X_train_pca, y_train)
y_pred_mlp = mlp.predict(X_test_pca)

print(" All models trained successfully")

#%% Step 4: Evaluation
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay

print("\n[4] Evaluating Models...")

from sklearn.metrics import precision_score, recall_score, f1_score, ConfusionMatrixDisplay

def evaluate_model(y_true, y_pred, model_name):
    """Comprehensive model evaluation"""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{model_name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }

# Evaluate all models
results = {}
print("\n" + "="*60)
print("EVALUATION RESULTS")
print("="*60)
results['Custom Bayesian'] = evaluate_model(y_test, y_pred_custom, "Custom Bayesian Classifier")
results['GaussianNB'] = evaluate_model(y_test, y_pred_bayes, "Scikit-learn GaussianNB")
results['MLP Neural Net'] = evaluate_model(y_test, y_pred_mlp, "MLP Neural Network")

#%% Step 5: Model Comparison
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
import pandas as pd
# Create comparison DataFrame
comparison_data = []
for model_name, metrics in results.items():
    row = {'Model': model_name}
    row.update(metrics)
    comparison_data.append(row)
df_comparison = pd.DataFrame(comparison_data)
print("\nPerformance Comparison:")
print(df_comparison.to_string(index=False))
# Visual comparison
def plot_comparison(results_df):
    """Visualize model performance comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        bars = ax.bar(results_df['Model'], results_df[metric], 
                     color=['skyblue', 'lightgreen', 'lightcoral'])
        ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
        ax.set_ylabel(metric, fontsize=12)
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        ax.set_xticks(range(len(results_df['Model'])))
        ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')

        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom')
    
    plt.suptitle('Pattern Recognition Model Performance Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()
plot_comparison(df_comparison)




#%% Step 8: Detailed Classification Reports
print("\n[8] Detailed Classification Reports...")

print("\n" + "="*60)
print("CUSTOM BAYESIAN CLASSIFIER ")
print("="*60)
print(classification_report(y_test, y_pred_custom, zero_division=0))

print("\n" + "="*60)
print("MLP NEURAL NETWORK ")
print("="*60)
print(classification_report(y_test, y_pred_mlp, zero_division=0))

#%% Step 9: Decision Boundaries Visualization (2D Projection)
print("\n[9] Visualizing Decision Boundaries...")

from sklearn.decomposition import PCA as PCA2D

def plot_decision_boundaries(models_dict, X, y, title_suffix=""):
    """Plot decision boundaries in 2D projection"""
    # Reduce to 2D for visualization
    pca_2d = PCA2D(n_components=2)
    X_2d = pca_2d.fit_transform(X)
    
    fig, axes = plt.subplots(1, len(models_dict), figsize=(5*len(models_dict), 5))
    
    if len(models_dict) == 1:
        axes = [axes]
    
    for idx, (model_name, model) in enumerate(models_dict.items()):
        ax = axes[idx]
        
        # Create mesh grid
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, (x_max - x_min) / 100),
                            np.arange(y_min, y_max, (y_max - y_min) / 100))
        
        # Project mesh points back and predict
        mesh_points = pca_2d.inverse_transform(np.c_[xx.ravel(), yy.ravel()])
        Z = model.predict(mesh_points)
        Z = Z.reshape(xx.shape)
        
        # Plot decision boundary
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        
        # Plot data points
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y, 
                           edgecolor='k', s=50, cmap='viridis', alpha=0.7)
        
        ax.set_xlabel('Principal Component 1')
        ax.set_ylabel('Principal Component 2')
        ax.set_title(f'{model_name}\nDecision Boundary')
    
    plt.suptitle(f'Decision Boundaries {title_suffix}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# Create models dictionary for visualization
models_dict = {
    'Custom Bayesian': custom_bayes,

}

# Use subset for faster visualization (first 3 classes)
if len(np.unique(y_train)) >= 3:
    mask = y_train < 3
    if np.sum(mask) > 10:  # Ensure we have enough samples
        X_subset = X_train_pca[mask]
        y_subset = y_train[mask]
        plot_decision_boundaries(models_dict, X_subset, y_subset, "(First 3 Persons)")
    else:
        print("  [NOTE] Not enough samples for decision boundary visualization")
else:
    print("  [NOTE] Need at least 3 classes for decision boundary visualization")

#%% Step 10: Summary and Conclusion
print("\n" + "="*60)
print("PROJECT SUMMARY")
print("="*60)

print("\nPattern Recognition Techniques Applied:")
print("1. PCA")
print(f"   - Dimensionality reduction from {X_train.shape[1]} to {pca.n_components_}")
print(f"   - Variance explained: {np.sum(pca.explained_variance_ratio_):.3f}")
print("   - Eigenfaces visualization")
print("")
print("2. Bayesian Classifier ")
print("   - Custom implementation with Gaussian PDF")
print("   - Maximum Likelihood Estimation (MLE)")
print("   - Bayes decision rule")
print("")
print("3. Neural Networks - Chapter 5")
print("   - Multi-Layer Perceptron (MLP)")
print("   - Sigmoid activation function")
print("   - Backpropagation learning")
print("")


print("\nBest Performing Model:")
best_model = df_comparison.loc[df_comparison['Accuracy'].idxmax()]
print(f"  {best_model['Model']} with accuracy: {best_model['Accuracy']:.4f}")

# %%
df_comparison.to_csv("results/metrics.csv", index=False)
print(f"\n Results saved to results/metrics.csv")

# Save the last figure (comparison plot) automatically
plt.figure(1)  # The comparison plot figure
plt.savefig("results/comparison.png", dpi=150, bbox_inches='tight')
print(f"Figure saved to results/comparison.png")
