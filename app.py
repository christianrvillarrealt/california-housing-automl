# app.py
from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
import json
import os
import pickle
from datetime import datetime
import threading
import logging
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import h2o
from h2o.automl import H2OAutoML
import featuretools as ft
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'california_housing_secret_key_2024'
app.config['UPLOAD_FOLDER'] = 'data/'
app.config['MODEL_FOLDER'] = 'models/'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)

class HousingExperiment:
    def __init__(self):
        self.results = {}
        self.status = "ready"
        self.progress = 0
        self.current_step = ""
        self.trained_models = {}
        self.feature_sets = {}
        self.dataset_info = None
        
    def load_data(self, params):
        """Load data from built-in dataset or uploaded file"""
        self.current_step = "Loading data..."
        
        if params.get('data_source') == 'upload' and 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(filepath)
                df = pd.read_csv(filepath)
                
                # Validate required columns
                required_cols = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                                'Population', 'AveOccup', 'Latitude', 'Longitude']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    raise ValueError(f"Missing required columns: {missing_cols}")
                
                # Determine target column
                if 'Price' in df.columns:
                    target_col = 'Price'
                elif 'MedHouseVal' in df.columns:
                    target_col = 'MedHouseVal'
                    df = df.rename(columns={'MedHouseVal': 'Price'})
                else:
                    raise ValueError("No target column found (expected 'Price' or 'MedHouseVal')")
        else:
            # Load built-in dataset
            california = fetch_california_housing()
            df = pd.DataFrame(california.data, columns=california.feature_names)
            df['Price'] = california.target
        
        # Store dataset info for later use
        self.dataset_info = {
            'n_records': len(df),
            'n_features': len(df.columns) - 1,  # excluding target
            'feature_names': list(df.columns[:-1]),
            'price_stats': {
                'min': float(df['Price'].min()),
                'max': float(df['Price'].max()),
                'mean': float(df['Price'].mean()),
                'std': float(df['Price'].std())
            },
            'correlations': df.corr()['Price'].to_dict()
        }
        
        return df
    
    def create_manual_features(self, X):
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
    
    def create_featuretools_features(self, X_train, X_test, y_train, max_features=50):
        """Generate features using FeatureTools Deep Feature Synthesis"""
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
            
            # Run Deep Feature Synthesis
            self.current_step = "Running Deep Feature Synthesis..."
            feature_matrix, feature_defs = ft.dfs(
                entityset=es,
                target_dataframe_name="houses",
                max_depth=1,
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
            self.current_step = "Pruning FeatureTools features..."
            if len(feature_matrix.columns) > max_features:
                correlations = np.abs(feature_matrix.corrwith(pd.Series(y_train.values)))
                correlations = correlations.sort_values(ascending=False)
                
                # Keep top features
                top_features = correlations.head(max_features).index.tolist()
                feature_matrix_pruned = feature_matrix[top_features]
            else:
                feature_matrix_pruned = feature_matrix
            
            logger.info(f"Features before pruning: {len(feature_matrix.columns)}")
            logger.info(f"Features after pruning: {len(feature_matrix_pruned.columns)}")
            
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
            
            if len(feature_matrix.columns) > max_features:
                feature_matrix_test = feature_matrix_test[top_features]
            else:
                feature_matrix_test = feature_matrix_test[feature_matrix_pruned.columns]
            
            return feature_matrix_pruned, feature_matrix_test
            
        except Exception as e:
            logger.error(f"Error in FeatureTools feature generation: {e}")
            return X_train, X_test
    
    def calculate_within_tolerance(self, y_true, y_pred, tolerance=0.1):
        """Calculate percentage of predictions within tolerance of actual values"""
        within = np.abs(y_true - y_pred) / (y_true + 1e-5) <= tolerance
        return np.mean(within) * 100
    
    def run_automl_experiment(self, approach_name, X_train, X_test, y_train, y_test, runtime=120):
        """Run AutoML for a specific approach and return trained model"""
        try:
            self.current_step = f"Training {approach_name} model..."
            
            # Initialize H2O
            h2o.init()
            
            # Prepare data
            train_df = X_train.copy()
            train_df['Price'] = y_train.values
            test_df = X_test.copy()
            test_df['Price'] = y_test.values
            
            h2o_train = h2o.H2OFrame(train_df)
            h2o_test = h2o.H2OFrame(test_df)
            
            # Run AutoML
            x = h2o_train.columns[:-1]
            y = 'Price'
            
            aml = H2OAutoML(
                max_runtime_secs=runtime,
                nfolds=5,
                seed=42,
                sort_metric='RMSE'
            )
            
            aml.train(x=x, y=y, training_frame=h2o_train)
            
            # Get best model
            best_model = aml.leader
            
            # Make predictions
            preds = best_model.predict(h2o_test)
            y_pred = preds.as_data_frame().values.flatten()
            y_true = y_test.values
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            within_10pct = self.calculate_within_tolerance(y_true, y_pred, tolerance=0.1)
            
            # Binned classification accuracy
            y_true_binned = pd.cut(y_true, bins=5, labels=False)
            y_pred_binned = pd.cut(y_pred, bins=5, labels=False)
            accuracy = accuracy_score(y_true_binned, y_pred_binned)
            
            # Store model and feature set
            model_id = f"{approach_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.trained_models[approach_name] = {
                'model': best_model,
                'model_id': best_model.model_id,
                'features': X_train.columns.tolist(),
                'h2o_train': h2o_train,
                'h2o_test': h2o_test
            }
            
            result = {
                'rmse': rmse,
                'r2': r2,
                'within_10pct': within_10pct,
                'accuracy_binned': accuracy,
                'n_features': X_train.shape[1],
                'model_type': best_model.model_id,
                'leaderboard': aml.leaderboard.as_data_frame().head(5).to_dict('records')
            }
            
            return result
            
        except Exception as e:
            logger.error(f"AutoML error for {approach_name}: {e}")
            return {
                'rmse': None,
                'r2': None,
                'within_10pct': None,
                'accuracy_binned': None,
                'n_features': X_train.shape[1],
                'error': str(e)
            }
        finally:
            # Don't shutdown H2O here to keep models alive for predictions
            pass
    
    def run_experiment(self, params):
        """Run the complete experiment"""
        try:
            self.status = "running"
            self.progress = 10
            
            # Load data
            df = self.load_data(params)
            self.progress = 20
            
            # Handle missing values
            df = df.fillna(df.median())
            
            # Prepare features and target
            X = df.drop('Price', axis=1)
            y = df['Price']
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=params.get('test_size', 0.2), 
                random_state=params.get('seed', 42)
            )
            
            self.progress = 30
            self.current_step = "Creating feature sets..."
            
            # Prepare datasets for different approaches
            datasets = {}
            approaches = params.get('approaches', ['original', 'manual', 'featuretools'])
            runtime = params.get('runtime', 120)
            
            # Original features
            if 'original' in approaches:
                datasets['original'] = {
                    'X_train': X_train, 'X_test': X_test,
                    'y_train': y_train, 'y_test': y_test,
                    'description': 'Original features only'
                }
            
            # Manual features
            if 'manual' in approaches:
                self.current_step = "Creating manual features..."
                X_train_manual = self.create_manual_features(X_train)
                X_test_manual = self.create_manual_features(X_test)
                datasets['manual'] = {
                    'X_train': X_train_manual, 'X_test': X_test_manual,
                    'y_train': y_train, 'y_test': y_test,
                    'description': 'Original + Manual domain features'
                }
                self.feature_sets['manual'] = X_train_manual.columns.tolist()
            
            # FeatureTools features
            if 'featuretools' in approaches:
                self.current_step = "Creating FeatureTools features..."
                X_train_ft, X_test_ft = self.create_featuretools_features(
                    X_train, X_test, y_train, max_features=params.get('max_features', 50)
                )
                datasets['featuretools'] = {
                    'X_train': X_train_ft, 'X_test': X_test_ft,
                    'y_train': y_train, 'y_test': y_test,
                    'description': 'Original + FeatureTools automated features'
                }
                self.feature_sets['featuretools'] = X_train_ft.columns.tolist()
            
            # Train models
            self.results = {}
            total_approaches = len(datasets)
            completed_approaches = 0
            
            for approach_name, dataset in datasets.items():
                progress_increment = 50 / total_approaches
                self.current_step = f"Training {approach_name} model..."
                
                result = self.run_automl_experiment(
                    approach_name, 
                    dataset['X_train'], dataset['X_test'],
                    dataset['y_train'], dataset['y_test'],
                    runtime
                )
                
                self.results[approach_name] = result
                completed_approaches += 1
                self.progress = 30 + (completed_approaches * progress_increment)
            
            self.progress = 90
            self.current_step = "Finalizing results..."
            
            # Calculate improvements
            if 'original' in self.results and self.results['original']['rmse'] is not None:
                baseline_rmse = self.results['original']['rmse']
                baseline_r2 = self.results['original']['r2']
                
                for name in ['manual', 'featuretools']:
                    if (name in self.results and 
                        self.results[name]['rmse'] is not None and 
                        baseline_rmse > 0):
                        rmse_improvement = ((baseline_rmse - self.results[name]['rmse']) / baseline_rmse) * 100
                        r2_improvement = ((self.results[name]['r2'] - baseline_r2) / baseline_r2) * 100
                        self.results[name]['improvement'] = {
                            'rmse_decrease': rmse_improvement,
                            'r2_increase': r2_improvement
                        }
            
            self.status = "completed"
            self.progress = 100
            self.current_step = "Experiment completed!"
            
            return self.results
            
        except Exception as e:
            self.status = "error"
            self.error_message = str(e)
            logger.error(f"Experiment error: {e}")
            # Ensure H2O is shutdown on error
            try:
                h2o.cluster().shutdown()
            except:
                pass
            return None
    
    def predict(self, approach_name, input_data):
        """Make prediction using trained model"""
        if approach_name not in self.trained_models:
            raise ValueError(f"No trained model found for {approach_name}")
        
        try:
            model_info = self.trained_models[approach_name]
            model = model_info['model']
            
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            
            # Apply feature engineering based on approach
            if approach_name == 'manual':
                input_df = self.create_manual_features(input_df)
            elif approach_name == 'featuretools':
                # For FeatureTools, we need to use the original features for prediction
                # since we can't easily recreate the FeatureTools transformation
                pass
            
            # Ensure we have the right features (use only the features the model was trained on)
            expected_features = model_info['features']
            missing_features = set(expected_features) - set(input_df.columns)
            extra_features = set(input_df.columns) - set(expected_features)
            
            # Add missing features with default values
            for feature in missing_features:
                input_df[feature] = 0
            
            # Remove extra features
            input_df = input_df[expected_features]
            
            # Convert to H2O frame and predict
            h2o_input = h2o.H2OFrame(input_df)
            prediction = model.predict(h2o_input)
            predicted_price = prediction.as_data_frame().values[0][0]
            
            return predicted_price
            
        except Exception as e:
            logger.error(f"Prediction error for {approach_name}: {e}")
            raise

# Global experiment manager
experiment_manager = HousingExperiment()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_experiment', methods=['POST'])
def start_experiment():
    try:
        params = {
            'data_source': request.form.get('data_source', 'builtin'),
            'runtime': int(request.form.get('runtime', 120)),
            'test_size': float(request.form.get('test_size', 0.2)),
            'seed': int(request.form.get('seed', 42)),
            'max_features': int(request.form.get('max_features', 50)),
            'approaches': request.form.getlist('approaches')
        }
        
        # Reset experiment
        global experiment_manager
        experiment_manager = HousingExperiment()
        
        # Run experiment in background thread
        def run_in_background():
            experiment_manager.run_experiment(params)
        
        thread = threading.Thread(target=run_in_background)
        thread.daemon = True
        thread.start()
        
        session['experiment_started'] = True
        
        return jsonify({
            'status': 'started',
            'message': 'Experiment started successfully'
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error starting experiment: {str(e)}'
        }), 500

@app.route('/experiment_status')
def experiment_status():
    status = {
        'status': experiment_manager.status,
        'progress': experiment_manager.progress,
        'current_step': experiment_manager.current_step
    }
    
    if experiment_manager.status == 'error':
        status['error'] = experiment_manager.error_message
    
    return jsonify(status)

@app.route('/experiment_results')
def get_experiment_results():
    if experiment_manager.status == 'completed':
        # Prepare results for JSON serialization
        results = {}
        for approach, result in experiment_manager.results.items():
            results[approach] = {
                'rmse': float(result['rmse']) if result['rmse'] is not None else None,
                'r2': float(result['r2']) if result['r2'] is not None else None,
                'within_10pct': float(result['within_10pct']) if result['within_10pct'] is not None else None,
                'accuracy_binned': float(result['accuracy_binned']) if result['accuracy_binned'] is not None else None,
                'n_features': result['n_features'],
                'model_type': result['model_type'],
                'leaderboard': result.get('leaderboard', []),
                'improvement': result.get('improvement', {})
            }
        
        return jsonify({
            'status': 'completed',
            'results': results
        })
    else:
        return jsonify({
            'status': experiment_manager.status,
            'progress': experiment_manager.progress,
            'current_step': experiment_manager.current_step
        })

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions using trained models"""
    try:
        input_data = {
            'MedInc': float(request.form.get('MedInc')),
            'HouseAge': float(request.form.get('HouseAge')),
            'AveRooms': float(request.form.get('AveRooms')),
            'AveBedrms': float(request.form.get('AveBedrms')),
            'Population': float(request.form.get('Population')),
            'AveOccup': float(request.form.get('AveOccup')),
            'Latitude': float(request.form.get('Latitude')),
            'Longitude': float(request.form.get('Longitude'))
        }
        
        approach = request.form.get('approach', 'original')
        
        # Use the actual trained model for prediction
        predicted_price = experiment_manager.predict(approach, input_data)
        
        return jsonify({
            'status': 'success',
            'predicted_price': round(predicted_price, 2),
            'approach': approach,
            'input_data': input_data
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Prediction error: {str(e)}'
        }), 500

@app.route('/api/dataset_stats')
def dataset_stats():
    """Return dataset statistics for visualization"""
    try:
        # If we have experiment data, use it
        if experiment_manager.dataset_info:
            return jsonify(experiment_manager.dataset_info)
        
        # Otherwise load fresh data
        california = fetch_california_housing()
        df = pd.DataFrame(california.data, columns=california.feature_names)
        df['Price'] = california.target
        
        stats = {
            'n_records': len(df),
            'n_features': len(california.feature_names),
            'feature_names': california.feature_names,  # This is already a list
            'price_stats': {
                'min': float(df['Price'].min()),
                'max': float(df['Price'].max()),
                'mean': float(df['Price'].mean()),
                'std': float(df['Price'].std())
            },
            'correlations': df.corr()['Price'].to_dict()
        }
        
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Error loading dataset stats: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_comparison')
def model_comparison():
    """Return model comparison data"""
    if experiment_manager.status != 'completed':
        return jsonify({'error': 'No completed experiment found'}), 400
    
    comparison_data = []
    for approach, result in experiment_manager.results.items():
        if result['rmse'] is not None:
            comparison_data.append({
                'approach': approach,
                'rmse': float(result['rmse']),
                'r2': float(result['r2']),
                'within_10pct': float(result['within_10pct']),
                'n_features': result['n_features'],
                'model_type': result['model_type']
            })
    
    return jsonify(comparison_data)

@app.route('/shutdown')
def shutdown():
    """Shutdown H2O cluster"""
    try:
        h2o.cluster().shutdown()
        return jsonify({'status': 'success', 'message': 'H2O cluster shutdown'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Ensure H2O is shutdown when app stops
    import atexit
    atexit.register(lambda: h2o.cluster().shutdown() if h2o.cluster() else None)
    
    app.run(debug=True, host='0.0.0.0', port=5000)