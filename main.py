"""
Stock Price Prediction using Deep Learning Neural Networks
Complete ML Pipeline with Advanced Neural Network Architectures

Author: Quantitative Trading System
Purpose: Predict stock price movements using LSTM, GRU, CNN-LSTM, and Bidirectional architectures
with comprehensive backtesting and evaluation

This script orchestrates:
1. Data loading and preprocessing
2. Feature engineering with technical indicators
3. Multiple neural network model training
4. Model evaluation and comparison
5. Realistic backtesting with transaction costs
6. Comprehensive visualization and reporting
"""

import os
import numpy as np
import pandas as pd
import yaml
import warnings
import tensorflow as tf
from datetime import datetime
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Import custom modules
from data_pipeline import DataPipeline
from feature_engineering import FeatureEngineer
from neural_network_models import NeuralNetworkModels
from evaluation import ModelEvaluation, Backtester
from visualization import Visualizer


class StockPredictionPipeline:
    """
    Complete machine learning pipeline for stock price prediction
    """
    
    def __init__(self, config_path='config.yaml'):
        """
        Initialize pipeline
        
        Parameters:
        -----------
        config_path : str
            Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        print("="*80)
        print(" STOCK PRICE PREDICTION - DEEP LEARNING PIPELINE")
        print("="*80)
        print(f"\nConfiguration loaded from: {config_path}")
        print(f"Tickers: {self.config['DATA']['tickers']}")
        print(f"Data period: {self.config['DATA']['start_date']} to {self.config['DATA']['end_date']}")
        
        # Initialize components
        self.data_pipeline = DataPipeline(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.nn_models = NeuralNetworkModels(self.config)
        self.evaluator = ModelEvaluation(self.config)
        self.backtester = Backtester(self.config)
        self.visualizer = Visualizer(self.config)
        
        # Create output directories
        self._create_directories()
        
        # Store results
        self.processed_data = None
        self.trained_models = {}
        self.predictions = {}
        self.evaluation_results = {}
    
    def _create_directories(self):
        """Create necessary output directories"""
        dirs = [
            self.config['DIRECTORIES']['data_raw'],
            self.config['DIRECTORIES']['data_processed'],
            self.config['DIRECTORIES']['models'],
            self.config['DIRECTORIES']['results'],
            self.config['DIRECTORIES']['visualizations'],
            self.config['DIRECTORIES']['logs']
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def run_full_pipeline(self):
        """
        Execute complete pipeline from data to backtesting
        
        Returns:
        --------
        dict
            Complete results dictionary
        """
        print("\n" + "="*80)
        print("STEP 1: DATA LOADING AND PREPROCESSING")
        print("="*80)
        
        # Load and prepare data
        self.processed_data = self.data_pipeline.prepare_pipeline()
        
        X_train = self.processed_data['X_train']
        y_train = self.processed_data['y_train']
        X_valid = self.processed_data['X_valid']
        y_valid = self.processed_data['y_valid']
        X_test = self.processed_data['X_test']
        y_test = self.processed_data['y_test']
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        print(f"\nInput shape for models: {input_shape}")
        print(f"  Sequence length: {input_shape[0]}")
        print(f"  Number of features: {input_shape[1]}")
        
        # =================================================================
        print("\n" + "="*80)
        print("STEP 2: BUILD NEURAL NETWORK MODELS")
        print("="*80)
        
        models = self.nn_models.build_all_models(input_shape)
        print(f"\n✓ Built {len(models)} models:")
        for model_name in models.keys():
            print(f"  - {model_name}")
        
        # =================================================================
        print("\n" + "="*80)
        print("STEP 3: TRAIN ALL MODELS")
        print("="*80)
        
        for model_name, model in models.items():
            print(f"\n{'-'*70}")
            self.nn_models.train_model(
                model, 
                X_train, y_train,
                X_valid, y_valid,
                model_name=model_name,
                verbose=1
            )
            
            self.trained_models[model_name] = model
        
        # =================================================================
        print("\n" + "="*80)
        print("STEP 4: GENERATE PREDICTIONS ON TEST SET")
        print("="*80)
        
        for model_name, model in self.trained_models.items():
            print(f"\nGenerating predictions for {model_name}...")
            
            y_pred_train = model.predict(X_train, verbose=0)
            y_pred_valid = model.predict(X_valid, verbose=0)
            y_pred_test = model.predict(X_test, verbose=0)
            
            self.predictions[model_name] = {
                'y_train': y_train,
                'y_pred_train': y_pred_train.flatten(),
                'y_valid': y_valid,
                'y_pred_valid': y_pred_valid.flatten(),
                'y_test': y_test,
                'y_pred_test': y_pred_test.flatten()
            }
            
            print(f"✓ Predictions generated")
        
        # =================================================================
        print("\n" + "="*80)
        print("STEP 5: EVALUATE MODELS ON TEST SET")
        print("="*80)
        
        for model_name, pred in self.predictions.items():
            metrics = self.evaluator.evaluate_predictions(
                pred['y_test'],
                pred['y_pred_test'],
                model_name=model_name
            )
            
            self.evaluation_results[model_name] = metrics
        
        # Compare all models
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        
        df_comparison = self.evaluator.compare_models({
            model_name: (self.predictions[model_name]['y_test'], 
                        self.predictions[model_name]['y_pred_test'])
            for model_name in self.predictions.keys()
        })
        
        # =================================================================
        print("\n" + "="*80)
        print("STEP 6: BACKTESTING BEST MODEL")
        print("="*80)
        
        # Find best model by R2 score
        best_model_name = df_comparison['R2'].idxmax()
        print(f"\nBest model: {best_model_name} (R² = {df_comparison.loc[best_model_name, 'R2']:.4f})")
        
        # Get best model predictions and prices
        closes = self.processed_data['closes'].values
        test_start_idx = len(y_train) + len(y_valid)
        test_prices = closes[test_start_idx + 20:]  # +20 for sequence length
        
        pred_returns = self.predictions[best_model_name]['y_pred_test']
        
        # Run backtest
        backtest_results = self.backtester.simulate_trading(
            pred_returns[:len(test_prices)],
            y_test[:len(test_prices)],
            test_prices[:len(y_test)]
        )
        
        self.backtester.print_backtest_report()
        
        # Calculate buy & hold return for comparison
        actual_returns = y_test
        buy_hold_equity = np.cumprod(1 + actual_returns)[-1] * self.config['BACKTESTING']['initial_capital']
        buy_hold_return = (buy_hold_equity - self.config['BACKTESTING']['initial_capital']) / self.config['BACKTESTING']['initial_capital']
        
        print(f"\nBuy & Hold Strategy:")
        print(f"  Final Capital: ${buy_hold_equity:,.2f}")
        print(f"  Total Return: {buy_hold_return:.2%}")
        
        # =================================================================
        print("\n" + "="*80)
        print("STEP 7: GENERATE VISUALIZATIONS")
        print("="*80)
        
        self._generate_visualizations(df_comparison, backtest_results, best_model_name)
        
        # =================================================================
        print("\n" + "="*80)
        print("PIPELINE COMPLETE!")
        print("="*80)
        
        return {
            'models': self.trained_models,
            'predictions': self.predictions,
            'evaluation': self.evaluation_results,
            'comparison': df_comparison,
            'backtest': backtest_results,
            'best_model': best_model_name
        }
    
    def _generate_visualizations(self, df_comparison, backtest_results, best_model_name):
        """
        Generate and save all visualizations
        
        Parameters:
        -----------
        df_comparison : pandas.DataFrame
            Model comparison metrics
        backtest_results : dict
            Backtesting results
        best_model_name : str
            Name of best performing model
        """
        print("\nGenerating visualizations...")
        viz_dir = self.config['DIRECTORIES']['visualizations']
        
        # 1. Training history
        fig = self.visualizer.plot_training_history(self.nn_models.histories)
        fig.savefig(f'{viz_dir}/01_training_history.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: training_history.png")
        
        # 2. Predictions vs Actual (Best Model)
        best_pred = self.predictions[best_model_name]
        fig = self.visualizer.plot_predictions_vs_actual(
            best_pred['y_test'],
            best_pred['y_pred_test'],
            model_name=best_model_name
        )
        fig.savefig(f'{viz_dir}/02_predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: predictions_vs_actual.png")
        
        # 3. Residuals Analysis
        fig = self.visualizer.plot_residuals(
            best_pred['y_test'],
            best_pred['y_pred_test'],
            model_name=best_model_name
        )
        fig.savefig(f'{viz_dir}/03_residuals_analysis.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: residuals_analysis.png")
        
        # 4. Equity Curve
        equity_curve = backtest_results['equity_curve']
        
        # Calculate buy & hold equity curve
        actual_returns = self.predictions[best_model_name]['y_test']
        cumulative_actual = np.cumprod(1 + actual_returns)
        buy_hold_equity = cumulative_actual * self.config['BACKTESTING']['initial_capital']
        
        fig = self.visualizer.plot_equity_curve(equity_curve, buy_hold_equity)
        fig.savefig(f'{viz_dir}/04_equity_curve.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: equity_curve.png")
        
        # 5. Drawdown
        fig = self.visualizer.plot_drawdown(equity_curve)
        fig.savefig(f'{viz_dir}/05_drawdown.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: drawdown.png")
        
        # 6. Returns Distribution
        fig = self.visualizer.plot_returns_distribution(
            actual_returns,
            backtest_results['portfolio_returns']
        )
        fig.savefig(f'{viz_dir}/06_returns_distribution.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: returns_distribution.png")
        
        # 7. Metrics Comparison
        metrics_dict = self.evaluation_results
        fig = self.visualizer.plot_metrics_comparison(metrics_dict)
        fig.savefig(f'{viz_dir}/07_metrics_comparison.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: metrics_comparison.png")
        
        # 8. Confusion Matrix
        fig = self.visualizer.plot_confusion_matrix(
            best_pred['y_test'],
            best_pred['y_pred_test'],
            model_name=best_model_name
        )
        fig.savefig(f'{viz_dir}/08_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: confusion_matrix.png")
        
        print(f"\n✓ All visualizations saved to: {viz_dir}/")
    
    def save_models(self):
        """Save trained models to disk"""
        models_dir = self.config['DIRECTORIES']['models']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for model_name, model in self.trained_models.items():
            filepath = f"{models_dir}/{model_name}_{timestamp}.h5"
            model.save(filepath)
            print(f"✓ Saved: {model_name} -> {filepath}")
    
    def generate_report(self):
        """
        Generate comprehensive text report of results
        
        Returns:
        --------
        str
            Formatted report text
        """
        report = []
        report.append("="*80)
        report.append("STOCK PRICE PREDICTION - COMPREHENSIVE BACKTEST REPORT")
        report.append("="*80)
        report.append("")
        
        report.append("CONFIGURATION")
        report.append("-"*80)
        report.append(f"Tickers: {self.config['DATA']['tickers']}")
        report.append(f"Data Period: {self.config['DATA']['start_date']} to {self.config['DATA']['end_date']}")
        report.append(f"Sequence Length: {self.config['MODEL']['sequence_length']}")
        report.append("")
        
        report.append("MODELS TRAINED")
        report.append("-"*80)
        for model_name in self.trained_models.keys():
            report.append(f"  • {model_name}")
        report.append("")
        
        report.append("EVALUATION METRICS")
        report.append("-"*80)
        for model_name, metrics in self.evaluation_results.items():
            report.append(f"\n{model_name}:")
            for metric_name, value in metrics.items():
                report.append(f"  {metric_name}: {value:.6f}")
        report.append("")
        
        if self.backtester.backtest_results:
            report.append("BACKTEST RESULTS")
            report.append("-"*80)
            results = self.backtester.backtest_results
            report.append(f"Initial Capital: ${self.config['BACKTESTING']['initial_capital']:,.2f}")
            report.append(f"Final Capital: ${results['final_capital']:,.2f}")
            report.append(f"Total Return: {results['total_return']:.2%}")
            report.append(f"Sharpe Ratio: {results['sharpe_ratio']:.4f}")
            report.append(f"Max Drawdown: {results['max_drawdown']:.2%}")
            report.append(f"Win Rate: {results['win_rate']:.2%}")
            report.append(f"Number of Trades: {results['num_trades']}")
        
        report_text = "\n".join(report)
        
        # Save report
        report_path = f"{self.config['DIRECTORIES']['results']}/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        print(f"\n✓ Report saved to: {report_path}")
        
        return report_text


def main():
    """
    Main execution function
    """
    # Initialize pipeline
    pipeline = StockPredictionPipeline('config.yaml')
    
    # Run full pipeline
    results = pipeline.run_full_pipeline()
    
    # Save models
    print("\n" + "="*80)
    print("SAVING MODELS")
    print("="*80)
    pipeline.save_models()
    
    # Generate report
    print("\n" + "="*80)
    print("GENERATING REPORT")
    print("="*80)
    report = pipeline.generate_report()
    print("\n" + report)
    
    print("\n" + "="*80)
    print("ALL PROCESSING COMPLETE")
    print("="*80)
    
    return results


if __name__ == "__main__":
    results = main()
