"""
Stock Price Prediction - Visualization Module
Comprehensive plotting and visualization functions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)


class Visualizer:
    """
    Visualization functions for model results and backtest analysis
    """
    
    def __init__(self, config):
        """
        Initialize visualizer
        
        Parameters:
        -----------
        config : dict
            Configuration
        """
        self.config = config
    
    def plot_training_history(self, histories, model_names=None):
        """
        Plot training and validation loss curves
        
        Parameters:
        -----------
        histories : dict
            Dictionary with keras training history objects
        model_names : list
            Names of models to plot (if None, plots all)
        """
        if model_names is None:
            model_names = list(histories.keys())
        
        n_models = len(model_names)
        fig, axes = plt.subplots(n_models, 1, figsize=(12, 5*n_models))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, model_name in enumerate(model_names):
            history = histories[model_name]
            
            ax = axes[idx]
            epochs = range(1, len(history.history['loss']) + 1)
            
            ax.plot(epochs, history.history['loss'], 'b-', label='Training Loss', linewidth=2)
            ax.plot(epochs, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
            
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Loss (MSE)', fontsize=12)
            ax.set_title(f'{model_name} - Training History', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_predictions_vs_actual(self, y_true, y_pred, model_name='Model', dates=None):
        """
        Plot predictions vs actual values
        
        Parameters:
        -----------
        y_true : numpy.ndarray
            Actual values
        y_pred : numpy.ndarray
            Predicted values
        model_name : str
            Name of model
        dates : pandas.DatetimeIndex
            Dates for x-axis (optional)
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        x = dates if dates is not None else np.arange(len(y_true))
        
        # Plot 1: Time series comparison
        ax1.plot(x, y_true, 'g-', label='Actual', linewidth=2, alpha=0.7)
        ax1.plot(x, y_pred, 'b--', label='Predicted', linewidth=2, alpha=0.7)
        ax1.set_xlabel('Date', fontsize=12)
        ax1.set_ylabel('Return', fontsize=12)
        ax1.set_title(f'{model_name} - Predictions vs Actual', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Scatter plot
        ax2.scatter(y_true, y_pred, alpha=0.5, s=30)
        
        # Add perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        ax2.set_xlabel('Actual Returns', fontsize=12)
        ax2.set_ylabel('Predicted Returns', fontsize=12)
        ax2.set_title('Predicted vs Actual Returns Scatter', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_residuals(self, y_true, y_pred, model_name='Model'):
        """
        Plot residuals analysis
        
        Parameters:
        -----------
        y_true : numpy.ndarray
            Actual values
        y_pred : numpy.ndarray
            Predicted values
        model_name : str
            Name of model
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residuals over time
        ax = axes[0, 0]
        ax.plot(residuals, 'b-', linewidth=1, alpha=0.7)
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_ylabel('Residuals', fontsize=11)
        ax.set_title('Residuals Over Time', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Histogram of residuals
        ax = axes[0, 1]
        ax.hist(residuals, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Residual Value', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Q-Q plot
        ax = axes[1, 0]
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Residuals vs predicted
        ax = axes[1, 1]
        ax.scatter(y_pred, residuals, alpha=0.5, s=30)
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Predicted Values', fontsize=11)
        ax.set_ylabel('Residuals', fontsize=11)
        ax.set_title('Residuals vs Predicted', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(f'{model_name} - Residuals Analysis', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        return fig
    
    def plot_equity_curve(self, equity_curve, buy_hold_curve=None, dates=None):
        """
        Plot equity curve from backtest
        
        Parameters:
        -----------
        equity_curve : numpy.ndarray
            Portfolio equity over time
        buy_hold_curve : numpy.ndarray
            Buy-and-hold benchmark equity (optional)
        dates : pandas.DatetimeIndex
            Dates for x-axis (optional)
        """
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Match lengths if buy_hold_curve is provided
        if buy_hold_curve is not None:
            min_len = min(len(equity_curve), len(buy_hold_curve))
            equity_curve = equity_curve[:min_len]
            buy_hold_curve = buy_hold_curve[:min_len]
        
        x = dates if dates is not None else np.arange(len(equity_curve))
        
        ax.plot(x, equity_curve, 'b-', linewidth=2, label='Strategy', alpha=0.8)
        
        if buy_hold_curve is not None:
            ax.plot(x, buy_hold_curve, 'g--', linewidth=2, label='Buy & Hold', alpha=0.8)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax.set_title('Backtest - Equity Curve', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Format y-axis as currency
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        plt.tight_layout()
        return fig
    
    def plot_drawdown(self, equity_curve, dates=None):
        """
        Plot drawdown over time
        
        Parameters:
        -----------
        equity_curve : numpy.ndarray
            Portfolio equity over time
        dates : pandas.DatetimeIndex
            Dates for x-axis (optional)
        """
        cumulative = equity_curve
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = dates if dates is not None else np.arange(len(drawdown))
        
        ax.fill_between(x, drawdown, 0, color='red', alpha=0.3)
        ax.plot(x, drawdown, 'r-', linewidth=2)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown', fontsize=12)
        ax.set_title('Portfolio Drawdown Over Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Format y-axis as percentage
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1%}'))
        
        plt.tight_layout()
        return fig
    
    def plot_returns_distribution(self, returns, model_returns=None):
        """
        Plot distribution of returns
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Actual returns
        model_returns : numpy.ndarray or pandas.Series
            Model/strategy returns (optional)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax = axes[0]
        ax.hist(returns, bins=50, color='skyblue', alpha=0.7, edgecolor='black', label='Actual')
        if model_returns is not None:
            ax.hist(model_returns, bins=50, color='orange', alpha=0.5, edgecolor='black', label='Model')
        ax.set_xlabel('Daily Return', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Daily Returns', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Cumulative returns
        ax = axes[1]
        cumulative_actual = (1 + returns).cumprod()
        ax.plot(cumulative_actual, 'b-', linewidth=2, label='Actual', alpha=0.8)
        
        if model_returns is not None:
            cumulative_model = (1 + model_returns).cumprod()
            ax.plot(cumulative_model, 'orange', linewidth=2, label='Model', alpha=0.8)
        
        ax.set_xlabel('Time Period', fontsize=12)
        ax.set_ylabel('Cumulative Return', fontsize=12)
        ax.set_title('Cumulative Returns', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_metrics_comparison(self, metrics_dict):
        """
        Plot comparison of metrics across models
        
        Parameters:
        -----------
        metrics_dict : dict
            Dictionary with format {model_name: metrics_dict}
        """
        df_metrics = pd.DataFrame(metrics_dict).T
        
        # Select key metrics to plot
        key_metrics = ['R2', 'Accuracy', 'Sharpe_Ratio', 'Max_Drawdown']
        available_metrics = [m for m in key_metrics if m in df_metrics.columns]
        
        n_metrics = len(available_metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 5))
        
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric in enumerate(available_metrics):
            ax = axes[idx]
            values = df_metrics[metric]
            colors = ['green' if v > 0 else 'red' for v in values]
            
            ax.bar(range(len(values)), values, color=colors, alpha=0.7, edgecolor='black')
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels(values.index, rotation=45, ha='right')
            ax.set_ylabel(metric, fontsize=11)
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name='Model'):
        """
        Plot confusion matrix for direction prediction
        
        Parameters:
        -----------
        y_true : numpy.ndarray
            Actual returns
        y_pred : numpy.ndarray
            Predicted returns
        model_name : str
            Name of model
        """
        from sklearn.metrics import confusion_matrix
        
        # Convert to binary (up/down)
        y_true_binary = (y_true > 0).astype(int)
        y_pred_binary = (y_pred > 0).astype(int)
        
        cm = confusion_matrix(y_true_binary, y_pred_binary)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                   xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'],
                   cbar_kws={'label': 'Count'})
        
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title(f'{model_name} - Confusion Matrix (Direction)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig
