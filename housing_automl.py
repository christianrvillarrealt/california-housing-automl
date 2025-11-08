"""
California Housing Price Prediction using AutoML and FeatureTools
Compares: Original Features, Manual Features, FeatureTools Features, Combined Features

USAGE:
    python housing_automl.py                           # Uses sklearn's built-in dataset
    python housing_automl.py --csv path/to/data.csv    # Uses custom CSV file
    python housing_automl.py --runtime 180             # Set custom AutoML runtime (seconds)
"""

import numpy as np
import pandas as pd
import argparse
import sys
import os
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Try to import FeatureTools with error handling
try:
    import featuretools as ft
    FEATURETOOLS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: FeatureTools not available - {e}")
    FEATURETOOLS_AVAILABLE = False

# Try to import H2O with error handling
try:
    import h2o
    from h2o.automl import H2OAutoML
    H2O_AVAILABLE = True
except ImportError as e:
    print(f"Warning: H2O not available - {e}")
    H2O_AVAILABLE = False

# ============================================================================
# COMMAND LINE ARGUMENTS
# ============================================================================
def parse_arguments():
    parser = argparse.ArgumentParser(
        description='California Housing Price Prediction with AutoML and FeatureTools'
    )
    parser.add_argument(
        '--csv',
        type=str,
        default=None,
        help='Path to custom CSV file (optional)'
    )
    parser.add_argument(
        '--runtime',
        type=int,
        default=120,
        help='Maximum runtime in seconds for each AutoML run (default: 120)'
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Test set proportion (default: 0.2)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--max-features',
        type=int,
        default=50,
        help='Maximum number of FeatureTools features to keep (default: 50)'
    )
    return parser.parse_args()

# ============================================================================
# DATA LOADING
# ============================================================================
def load_data(csv_path=None):
    """Load housing data from CSV or sklearn dataset"""
    if csv_path:
        print(f"Loading data from: {csv_path}")
        if not os.path.exists(csv_path):
            print(f"ERROR: File not found: {csv_path}")
            sys.exit(1)
        
        df = pd.read_csv(csv_path)
        print(f"Loaded CSV with shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Validate required columns
        required_cols = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                        'Population', 'AveOccup', 'Latitude', 'Longitude']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}")
            sys.exit(1)
        
        # Determine target column
        if 'Price' in df.columns:
            target_col = 'Price'
        elif 'MedHouseVal' in df.columns:
            target_col = 'MedHouseVal'
            df = df.rename(columns={'MedHouseVal': 'Price'})
        else:
            print("ERROR: No target column found (expected 'Price' or 'MedHouseVal')")
            sys.exit(1)
        
        print(f"Using '{target_col}' as target variable")
        
    else:
        print("Loading California housing dataset from sklearn...")
        california = fetch_california_housing()
        df = pd.DataFrame(california.data, columns=california.feature_names)
        df['Price'] = california.target
    
    return df

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================
def create_manual_features(X):
    """Create manual features based on California housing domain knowledge"""
    X_manual = X.copy()
    
    # Geographic features
    X_manual['is_northern_ca'] = (X['Latitude'] > 37.5).astype(int)
    X_manual['is_coastal'] = (X['Longitude'] > -121.0).astype(int)
    
    # Distance features (approximate distances to major cities)
    X_manual['dist_to_sf'] = np.sqrt(
        (X['Latitude'] - 37.77)**2 + (X['Longitude'] + 122.42)**2
    )
    X_manual['dist_to_la'] = np.sqrt(
        (X['Latitude'] - 34.05)**2 + (X['Longitude'] + 118.24)**2
    )
    
    # Household composition features
    X_manual['rooms_per_household'] = X['AveRooms']
    X_manual['bedrooms_per_room'] = X['AveBedrms'] / (X['AveRooms'] + 1e-5)
    X_manual['people_per_room'] = X['AveOccup'] / (X['AveRooms'] + 1e-5)
    
    # Income-based features
    X_manual['income_per_room'] = X['MedInc'] / (X['AveRooms'] + 1e-5)
    X_manual['income_per_person'] = X['MedInc'] / (X['AveOccup'] + 1e-5)
    
    # Non-linear transformations
    X_manual['medinc_squared'] = X['MedInc'] ** 2
    X_manual['medinc_log'] = np.log1p(X['MedInc'])
    X_manual['rooms_log'] = np.log1p(X['AveRooms'])
    
    # Interaction features
    X_manual['income_rooms_interaction'] = X['MedInc'] * X['AveRooms']
    X_manual['income_age_interaction'] = X['MedInc'] * X['HouseAge']
    X_manual['coastal_income_interaction'] = X_manual['is_coastal'] * X['MedInc']
    
    return X_manual

def create_featuretools_features(X_train, X_test, y_train, max_features=50):
    """Generate features using FeatureTools Deep Feature Synthesis"""
    if not FEATURETOOLS_AVAILABLE:
        print("FeatureTools not available. Returning original features.")
        return X_train, X_test
    
    try:
        # Prepare data for FeatureTools
        train_df = X_train.copy()
        train_df['id'] = range(len(train_df))
        train_df['Price'] = y_train.values
        
        # Create EntitySet
        es = ft.EntitySet(id="housing")
        
        # Add main entity
        es = es.add_dataframe(
            dataframe_name="houses",
            dataframe=train_df,
            index="id"
        )
        
        # Run Deep Feature Synthesis with limited depth to avoid too many features
        print("Running Deep Feature Synthesis...")
        feature_matrix, feature_defs = ft.dfs(
            entityset=es,
            target_dataframe_name="houses",
            max_depth=1,  # Reduced depth to limit feature explosion
            verbose=False,
            features_only=False,
            n_jobs=1
        )
        
        # Remove the id and Price columns
        feature_matrix = feature_matrix.drop(['id', 'Price'], axis=1, errors='ignore')
        
        # Handle infinite and missing values
        feature_matrix = feature_matrix.replace([np.inf, -np.inf], np.nan)
        feature_matrix = feature_matrix.fillna(feature_matrix.median())
        
        # Prune features by correlation with price
        print("Pruning features by correlation with target...")
        correlations = np.abs(feature_matrix.corrwith(pd.Series(y_train.values)))
        correlations = correlations.sort_values(ascending=False)
        
        # Keep top features
        top_features = correlations.head(max_features).index.tolist()
        feature_matrix_pruned = feature_matrix[top_features]
        
        print(f"Features before pruning: {len(feature_matrix.columns)}")
        print(f"Features after pruning: {len(feature_matrix_pruned.columns)}")
        
        # Apply same transformations to test set
        test_df = X_test.copy()
        test_df['id'] = range(len(test_df))
        
        # Create test feature matrix using same feature definitions
        feature_matrix_test = ft.calculate_feature_matrix(
            features=feature_defs,
            entityset=es.add_dataframe(
                dataframe_name="test_houses",
                dataframe=test_df,
                index="id"
            ),
            instance_ids=test_df['id'].tolist()
        )
        
        feature_matrix_test = feature_matrix_test.drop(['id'], axis=1, errors='ignore')
        feature_matrix_test = feature_matrix_test.replace([np.inf, -np.inf], np.nan)
        feature_matrix_test = feature_matrix_test.fillna(feature_matrix_test.median())
        feature_matrix_test = feature_matrix_test[top_features]
        
        return feature_matrix_pruned, feature_matrix_test
    
    except Exception as e:
        print(f"Error in FeatureTools feature generation: {e}")
        print("Returning original features as fallback...")
        return X_train, X_test

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    args = parse_arguments()
    
    print("=" * 80)
    print("CALIFORNIA HOUSING PRICE PREDICTION - AutoML + FeatureTools")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Data Source: {'CSV: ' + args.csv if args.csv else 'sklearn built-in dataset'}")
    print(f"  AutoML Runtime: {args.runtime} seconds per model")
    print(f"  Test Size: {args.test_size * 100:.0f}%")
    print(f"  Random Seed: {args.seed}")
    print(f"  Max FeatureTools Features: {args.max_features}")
    
    # Check required packages
    if not H2O_AVAILABLE:
        print("ERROR: H2O is required but not available. Please install with: pip install h2o")
        sys.exit(1)
    
    # ============================================================================
    # STEP 1: DATA PREPARATION
    # ============================================================================
    print("\n[STEP 1] Loading and Preparing Data...")
    
    df = load_data(args.csv)

    print(f"Dataset shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    print(f"\nFirst few rows:\n{df.head()}")

    # Check for missing values
    missing_vals = df.isnull().sum()
    if missing_vals.sum() > 0:
        print(f"\nMissing values found:\n{missing_vals[missing_vals > 0]}")
        # Fill missing values
        df = df.fillna(df.median())
    else:
        print(f"\nNo missing values found.")

    # Train-test split
    X = df.drop('Price', axis=1)
    y = df['Price']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )

    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    # ============================================================================
    # STEP 2: FEATURE ENGINEERING
    # ============================================================================
    print("\n[STEP 2] Feature Engineering...")

    # Manual features
    print("\n[2A] Generating Manual Features...")
    X_train_manual = create_manual_features(X_train)
    X_test_manual = create_manual_features(X_test)
    print(f"Manual features created: {X_train_manual.shape[1]} total features")

    # FeatureTools features
    print("\n[2B] Generating FeatureTools Features...")
    X_train_ft, X_test_ft = create_featuretools_features(
        X_train, X_test, y_train, max_features=args.max_features
    )
    print(f"FeatureTools features created: {X_train_ft.shape[1]} features")

    # ============================================================================
    # STEP 3: BUILD EXPERIMENTAL DATASETS
    # ============================================================================
    print("\n[STEP 3] Building Experimental Datasets...")

    datasets = {}
    
    # Dataset 1: Original Features Only
    datasets['original'] = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'description': 'Original features only'
    }
    
    # Dataset 2: Original + Manual Features
    datasets['manual'] = {
        'X_train': X_train_manual,
        'X_test': X_test_manual,
        'y_train': y_train,
        'y_test': y_test,
        'description': 'Original + Manual domain features'
    }
    
    # Dataset 3: Original + FeatureTools Features
    datasets['featuretools'] = {
        'X_train': X_train_ft,
        'X_test': X_test_ft,
        'y_train': y_train,
        'y_test': y_test,
        'description': 'Original + FeatureTools automated features'
    }
    
    # Dataset 4: Combined (Original + Manual + FeatureTools)
    # Remove duplicate columns before combining
    ft_features_to_add = X_train_ft.columns.difference(X_train_manual.columns)
    X_train_combined = pd.concat([
        X_train_manual.reset_index(drop=True),
        X_train_ft[ft_features_to_add].reset_index(drop=True)
    ], axis=1)
    
    X_test_combined = pd.concat([
        X_test_manual.reset_index(drop=True),
        X_test_ft[ft_features_to_add].reset_index(drop=True)
    ], axis=1)
    
    datasets['combined'] = {
        'X_train': X_train_combined,
        'X_test': X_test_combined,
        'y_train': y_train,
        'y_test': y_test,
        'description': 'All features combined'
    }

    for name, data in datasets.items():
        print(f"{name.upper()}: {data['X_train'].shape[1]} features - {data['description']}")

    # ============================================================================
    # STEP 4: H2O AutoML TRAINING AND EVALUATION
    # ============================================================================
    print("\n[STEP 4] Starting H2O Cluster and Running AutoML...")

    # Initialize H2O
    try:
        h2o.init()
    except Exception as e:
        print(f"Error initializing H2O: {e}")
        sys.exit(1)

    def calculate_within_tolerance(y_true, y_pred, tolerance=0.1):
        """Calculate percentage of predictions within tolerance of actual values"""
        within = np.abs(y_true - y_pred) / (y_true + 1e-5) <= tolerance
        return np.mean(within) * 100

    def evaluate_dataset(name, dataset, max_runtime_secs=120):
        """Train AutoML and evaluate on a dataset"""
        print(f"\n{'=' * 80}")
        print(f"TRAINING: {name.upper()} - {dataset['description']}")
        print(f"{'=' * 80}")
        
        try:
            # Prepare H2O frames
            train_df = dataset['X_train'].copy()
            train_df['Price'] = dataset['y_train'].values
            test_df = dataset['X_test'].copy()
            test_df['Price'] = dataset['y_test'].values
            
            h2o_train = h2o.H2OFrame(train_df)
            h2o_test = h2o.H2OFrame(test_df)
            
            # Define predictors and response
            x = h2o_train.columns[:-1]
            y = 'Price'
            
            # Run AutoML
            print(f"Running AutoML (max runtime: {max_runtime_secs}s)...")
            aml = H2OAutoML(
                max_runtime_secs=max_runtime_secs,
                nfolds=5,
                seed=args.seed,
                sort_metric='RMSE'
            )
            
            aml.train(x=x, y=y, training_frame=h2o_train)
            
            # Get best model
            best_model = aml.leader
            print(f"\nBest Model: {best_model.model_id}")
            
            # Get leaderboard
            lb = aml.leaderboard
            print(f"\nTop 5 Models from Leaderboard:")
            print(lb.head(5))
            
            # Make predictions
            preds = best_model.predict(h2o_test)
            y_pred = preds.as_data_frame().values.flatten()
            y_true = dataset['y_test'].values
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            within_10pct = calculate_within_tolerance(y_true, y_pred, tolerance=0.1)
            
            # Binned classification accuracy (for additional evaluation)
            y_true_binned = pd.cut(y_true, bins=5, labels=False)
            y_pred_binned = pd.cut(y_pred, bins=5, labels=False)
            accuracy = accuracy_score(y_true_binned, y_pred_binned)
            
            results = {
                'model': best_model,
                'rmse': rmse,
                'r2': r2,
                'within_10pct': within_10pct,
                'accuracy_binned': accuracy,
                'n_features': dataset['X_train'].shape[1]
            }
            
            print(f"\n{'─' * 80}")
            print(f"RESULTS - {name.upper()}")
            print(f"{'─' * 80}")
            print(f"Number of Features: {results['n_features']}")
            print(f"RMSE: {rmse:.4f}")
            print(f"R² Score: {r2:.4f}")
            print(f"Within 10% Tolerance: {within_10pct:.2f}%")
            print(f"Binned Accuracy: {accuracy:.4f}")
            
            return results
            
        except Exception as e:
            print(f"Error evaluating dataset {name}: {e}")
            return None

    # Train and evaluate all datasets
    results = {}
    for name, dataset in datasets.items():
        result = evaluate_dataset(name, dataset, max_runtime_secs=args.runtime)
        if result is not None:
            results[name] = result
        else:
            print(f"Failed to evaluate dataset: {name}")

    if not results:
        print("No successful model evaluations. Exiting.")
        h2o.cluster().shutdown(prompt=False)
        sys.exit(1)

    # ============================================================================
    # STEP 5: COMPARISON AND FINAL RESULTS
    # ============================================================================
    print("\n" + "=" * 80)
    print("FINAL COMPARISON - ALL APPROACHES")
    print("=" * 80)

    comparison_df = pd.DataFrame({
        'Approach': [datasets[k]['description'] for k in results.keys()],
        'Features': [results[k]['n_features'] for k in results.keys()],
        'RMSE': [results[k]['rmse'] for k in results.keys()],
        'R²': [results[k]['r2'] for k in results.keys()],
        'Within 10%': [f"{results[k]['within_10pct']:.2f}%" for k in results.keys()],
        'Binned Acc': [results[k]['accuracy_binned'] for k in results.keys()]
    })

    print("\n", comparison_df.to_string(index=False))

    # Calculate improvements
    if 'original' in results:
        baseline_rmse = results['original']['rmse']
        baseline_r2 = results['original']['r2']

        print("\n" + "=" * 80)
        print("IMPROVEMENTS OVER BASELINE (Original Features)")
        print("=" * 80)

        for name in ['manual', 'featuretools', 'combined']:
            if name in results:
                rmse_improvement = ((baseline_rmse - results[name]['rmse']) / baseline_rmse) * 100
                r2_improvement = ((results[name]['r2'] - baseline_r2) / baseline_r2) * 100
                
                print(f"\n{datasets[name]['description'].upper()}:")
                print(f"  RMSE Decrease: {rmse_improvement:+.2f}%")
                print(f"  R² Increase: {r2_improvement:+.2f}%")
                print(f"  Within 10% Tolerance: {results[name]['within_10pct']:.2f}%")

        # Determine best approach
        best_approach = min(results.keys(), key=lambda k: results[k]['rmse'])
        print("\n" + "=" * 80)
        print(f"BEST PERFORMING APPROACH: {datasets[best_approach]['description'].upper()}")
        print(f"RMSE: {results[best_approach]['rmse']:.4f}")
        print(f"R²: {results[best_approach]['r2']:.4f}")
        print("=" * 80)

    # Shutdown H2O
    h2o.cluster().shutdown(prompt=False)

    print("\n✓ Experiment completed successfully!")

if __name__ == "__main__":
    main()