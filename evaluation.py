"""
Stock Price Prediction - Evaluation and Backtesting Module
Comprehensive evaluation metrics and trading simulation
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             mean_absolute_percentage_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score)
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluation:
    """
    Evaluate model predictions using various metrics
    """
    
    def __init__(self, config):
        """
        Initialize evaluation module
        
        Parameters:
        -----------
        config : dict
            Configuration with evaluation settings
        """
        self.config = config
        self.metrics_results = {}
    
    # =========================================================================
    # REGRESSION METRICS
    # =========================================================================
    
    @staticmethod
    def mse(y_true, y_pred):
        """Mean Squared Error"""
        return mean_squared_error(y_true, y_pred)
    
    @staticmethod
    def rmse(y_true, y_pred):
        """Root Mean Squared Error"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mae(y_true, y_pred):
        """Mean Absolute Error"""
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def mape(y_true, y_pred):
        """Mean Absolute Percentage Error"""
        return mean_absolute_percentage_error(y_true, y_pred)
    
    @staticmethod
    def r2(y_true, y_pred):
        """R-squared Score"""
        return r2_score(y_true, y_pred)
    
    # =========================================================================
    # CLASSIFICATION METRICS
    # =========================================================================
    
    @staticmethod
    def accuracy(y_true, y_pred):
        """Accuracy Score"""
        y_pred_binary = (y_pred > 0).astype(int)
        y_true_binary = (y_true > 0).astype(int)
        return accuracy_score(y_true_binary, y_pred_binary)
    
    @staticmethod
    def precision(y_true, y_pred):
        """Precision Score"""
        y_pred_binary = (y_pred > 0).astype(int)
        y_true_binary = (y_true > 0).astype(int)
        return precision_score(y_true_binary, y_pred_binary, zero_division=0)
    
    @staticmethod
    def recall(y_true, y_pred):
        """Recall Score"""
        y_pred_binary = (y_pred > 0).astype(int)
        y_true_binary = (y_true > 0).astype(int)
        return recall_score(y_true_binary, y_pred_binary, zero_division=0)
    
    @staticmethod
    def f1(y_true, y_pred):
        """F1 Score"""
        y_pred_binary = (y_pred > 0).astype(int)
        y_true_binary = (y_true > 0).astype(int)
        return f1_score(y_true_binary, y_pred_binary, zero_division=0)
    
    # =========================================================================
    # FINANCIAL METRICS
    # =========================================================================
    
    @staticmethod
    def directional_accuracy(y_true, y_pred):
        """
        Percentage of correct direction predictions
        
        Parameters:
        -----------
        y_true : numpy.ndarray
            Actual returns
        y_pred : numpy.ndarray
            Predicted returns
            
        Returns:
        --------
        float
            Directional accuracy (0-1)
        """
        true_direction = np.sign(y_true)
        pred_direction = np.sign(y_pred)
        return np.mean(true_direction == pred_direction)
    
    @staticmethod
    def sharpe_ratio(returns, risk_free_rate=0.02):
        """
        Calculate Sharpe Ratio
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Daily returns
        risk_free_rate : float
            Annual risk-free rate
            
        Returns:
        --------
        float
            Sharpe ratio (annualized)
        """
        excess_returns = returns - risk_free_rate / 252
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns)
    
    @staticmethod
    def sortino_ratio(returns, risk_free_rate=0.02):
        """
        Calculate Sortino Ratio (only penalizes downside volatility)
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Daily returns
        risk_free_rate : float
            Annual risk-free rate
            
        Returns:
        --------
        float
            Sortino ratio (annualized)
        """
        excess_returns = returns - risk_free_rate / 252
        downside_std = np.std(excess_returns[excess_returns < 0])
        
        if downside_std == 0:
            return 0
        
        return np.sqrt(252) * np.mean(excess_returns) / downside_std
    
    @staticmethod
    def max_drawdown(returns):
        """
        Calculate Maximum Drawdown
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Daily returns
            
        Returns:
        --------
        float
            Maximum drawdown (negative value)
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    @staticmethod
    def calmar_ratio(returns):
        """
        Calculate Calmar Ratio (return / max drawdown)
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Daily returns
            
        Returns:
        --------
        float
            Calmar ratio
        """
        annual_return = returns.mean() * 252
        max_dd = ModelEvaluation.max_drawdown(returns)
        
        if max_dd == 0:
            return 0
        
        return annual_return / abs(max_dd)
    
    @staticmethod
    def win_rate(returns):
        """
        Calculate win rate (% of positive returns)
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Daily returns
            
        Returns:
        --------
        float
            Win rate (0-1)
        """
        return np.mean(returns > 0)
    
    @staticmethod
    def profit_factor(returns):
        """
        Calculate profit factor (sum of gains / sum of losses)
        
        Parameters:
        -----------
        returns : numpy.ndarray or pandas.Series
            Daily returns
            
        Returns:
        --------
        float
            Profit factor
        """
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        
        if losses == 0:
            return np.inf if gains > 0 else 0
        
        return gains / losses
    
    def evaluate_predictions(self, y_true, y_pred, model_name='Model'):
        """
        Evaluate predictions using multiple metrics
        
        Parameters:
        -----------
        y_true : numpy.ndarray
            Actual values
        y_pred : numpy.ndarray
            Predicted values
        model_name : str
            Name of model for reporting
            
        Returns:
        --------
        dict
            Dictionary with all metrics
        """
        metrics = {}
        
        print(f"\n{'='*70}")
        print(f"EVALUATION RESULTS: {model_name}")
        print(f"{'='*70}")
        
        # Regression metrics
        print("\nRegression Metrics:")
        metrics['MSE'] = self.mse(y_true, y_pred)
        print(f"  MSE:  {metrics['MSE']:.6f}")
        
        metrics['RMSE'] = self.rmse(y_true, y_pred)
        print(f"  RMSE: {metrics['RMSE']:.6f}")
        
        metrics['MAE'] = self.mae(y_true, y_pred)
        print(f"  MAE:  {metrics['MAE']:.6f}")
        
        metrics['MAPE'] = self.mape(y_true, y_pred)
        print(f"  MAPE: {metrics['MAPE']:.4%}")
        
        metrics['R2'] = self.r2(y_true, y_pred)
        print(f"  R²:   {metrics['R2']:.6f}")
        
        # Classification metrics (on direction)
        print("\nDirection Classification Metrics:")
        metrics['Accuracy'] = self.accuracy(y_true, y_pred)
        print(f"  Accuracy:  {metrics['Accuracy']:.4%}")
        
        metrics['Precision'] = self.precision(y_true, y_pred)
        print(f"  Precision: {metrics['Precision']:.4%}")
        
        metrics['Recall'] = self.recall(y_true, y_pred)
        print(f"  Recall:    {metrics['Recall']:.4%}")
        
        metrics['F1'] = self.f1(y_true, y_pred)
        print(f"  F1-Score:  {metrics['F1']:.4%}")
        
        # Financial metrics
        print("\nFinancial Metrics:")
        metrics['Directional_Accuracy'] = self.directional_accuracy(y_true, y_pred)
        print(f"  Directional Accuracy: {metrics['Directional_Accuracy']:.4%}")
        
        self.metrics_results[model_name] = metrics
        return metrics
    
    def compare_models(self, models_predictions):
        """
        Compare multiple models
        
        Parameters:
        -----------
        models_predictions : dict
            Dictionary with format {model_name: (y_true, y_pred)}
            
        Returns:
        --------
        pandas.DataFrame
            Comparison table
        """
        comparison = {}
        
        for model_name, (y_true, y_pred) in models_predictions.items():
            metrics = self.evaluate_predictions(y_true, y_pred, model_name)
            comparison[model_name] = metrics
        
        df_comparison = pd.DataFrame(comparison).T
        
        print(f"\n{'='*70}")
        print("MODEL COMPARISON")
        print(f"{'='*70}")
        print(df_comparison.round(6))
        
        return df_comparison


class Backtester:
    """
    Backtest trading strategies based on model predictions
    """
    
    def __init__(self, config):
        """
        Initialize backtester
        
        Parameters:
        -----------
        config : dict
            Configuration with backtesting parameters
        """
        self.config = config
        self.backtest_results = None
    
    def simulate_trading(self, predictions, actual_returns, prices):
        """
        Simulate trading strategy based on predictions
        
        Parameters:
        -----------
        predictions : numpy.ndarray
            Model predictions (returns)
        actual_returns : numpy.ndarray
            Actual returns
        prices : numpy.ndarray
            Actual prices (for calculating position values)
            
        Returns:
        --------
        dict
            Backtest results with equity curve and metrics
        """
        cfg = self.config['BACKTESTING']
        
        capital = cfg['initial_capital']
        commission = cfg['commission']
        slippage = cfg['slippage']
        position_size = cfg['position_size']
        
        # Handle multi-dimensional price arrays (from multiple tickers)
        if isinstance(prices, np.ndarray) and prices.ndim > 1:
            prices = prices[:, 0]
        
        # Ensure 1D arrays
        predictions = np.asarray(predictions).flatten()
        actual_returns = np.asarray(actual_returns).flatten()
        prices = np.asarray(prices).flatten()
        
        print(f"\n📊 Backtesting Configuration:")
        print(f"  Initial Capital: ${capital:,.2f}")
        print(f"  Position Size: {position_size*100:.1f}%")
        print(f"  Commission: {commission*100:.2f}%")
        print(f"  Slippage: {slippage*100:.2f}%")
        print(f"  Predictions shape: {predictions.shape}")
        print(f"  Prices shape: {prices.shape}")
        
        # Initialize
        equity_curve = [float(capital)]
        cash = float(capital)
        position = 0  # 0 = no position, >0 = holding
        position_entry_price = 0
        position_entry_index = 0
        
        trades = []
        portfolio_values = [capital]
        
        n_periods = min(len(predictions), len(prices) - 1)
        
        print(f"\n🔄 Starting backtesting loop for {n_periods} periods...")
        
        # Calculate rolling volatility for adaptive thresholds
        returns_window = 20
        
        for i in range(n_periods - 1):
            current_capital = equity_curve[-1]
            current_price = float(prices[i])
            next_price = float(prices[i + 1])
            
            # Current position value
            if position > 0:
                position_value = position * current_price
                unrealized_pl = (current_price - position_entry_price) * position
            else:
                position_value = 0
                unrealized_pl = 0
            
            total_value = cash + position_value
            
            # Generate signal based on adjusted criteria
            pred_return = float(predictions[i])
            
            # **ADJUSTED SIGNAL GENERATION** - More aggressive
            # Use multiple criteria:
            # 1. Predicted return direction
            # 2. Strength of signal
            # 3. Position management
            
            buy_signal = False
            sell_signal = False
            
            # BUY conditions (adjusted to generate more trades)
            if position == 0 and pred_return > 0.001:  # LOWERED threshold
                buy_signal = True
            
            # SELL conditions
            if position > 0:
                # Take profit: if predicted return is negative
                if pred_return < -0.001:  # LOWERED threshold
                    sell_signal = True
                
                # Stop loss: if loss exceeds 2%
                current_loss_pct = (current_price - position_entry_price) / position_entry_price
                if current_loss_pct < -0.02:
                    sell_signal = True
                
                # Time-based exit: hold for max 10 days
                if i - position_entry_index > 10:
                    sell_signal = True
            
            # Execute trades
            if buy_signal and position == 0 and cash > 0:
                # Enter LONG position
                entry_price = current_price * (1 + slippage)
                position_size_amount = current_capital * position_size
                
                # Can only buy if we have enough cash
                if position_size_amount > 0:
                    position = position_size_amount / entry_price
                    cash -= position_size_amount * (1 + commission)
                    position_entry_price = entry_price
                    position_entry_index = i
                    
                    trades.append({
                        'Date': i,
                        'Type': 'BUY',
                        'Price': float(current_price),
                        'Position Size': position,
                        'Capital Used': position_size_amount,
                        'Reason': f'Predicted Return: {pred_return:.4f}'
                    })
                    print(f"  📈 BUY  at index {i}: price=${current_price:.2f}, signal={pred_return:.4f}")
            
            elif sell_signal and position > 0:
                # Exit position
                exit_price = current_price * (1 - slippage)
                exit_value = position * exit_price
                commission_cost = exit_value * commission
                net_proceeds = exit_value - commission_cost
                
                trade_return = (net_proceeds - (position * position_entry_price)) / (position * position_entry_price)
                cash += net_proceeds
                
                trades.append({
                    'Date': i,
                    'Type': 'SELL',
                    'Entry Price': float(position_entry_price),
                    'Exit Price': float(current_price),
                    'Position Size': position,
                    'Proceeds': net_proceeds,
                    'Trade Return': trade_return,
                    'Reason': f'Predicted Return: {pred_return:.4f}'
                })
                
                print(f"  📉 SELL at index {i}: price=${current_price:.2f}, return={trade_return*100:.2f}%, signal={pred_return:.4f}")
                
                position = 0
                position_entry_price = 0
            
            # Calculate portfolio value
            if position > 0:
                position_value = position * current_price
            else:
                position_value = 0
            
            total_value = cash + position_value
            equity_curve.append(float(total_value))
            portfolio_values.append(total_value)
        
        # Close any open position at end
        if position > 0:
            exit_price = float(prices[-1]) * (1 - slippage)
            exit_value = position * exit_price
            commission_cost = exit_value * commission
            cash += exit_value - commission_cost
            
            trades.append({
                'Date': n_periods - 1,
                'Type': 'SELL (Close)',
                'Exit Price': float(prices[-1]),
                'Position Size': position,
                'Reason': 'End of period'
            })
            print(f"  🔚 CLOSE at end: price=${prices[-1]:.2f}")
        
        # Convert to arrays
        equity_curve = np.array([float(x) for x in equity_curve], dtype=np.float64)
        
        # Calculate returns properly
        if len(equity_curve) > 1:
            portfolio_returns = np.diff(equity_curve) / np.maximum(equity_curve[:-1], 1e-10)
        else:
            portfolio_returns = np.array([0.0])
        
        # Calculate metrics
        total_return = (equity_curve[-1] - capital) / capital if capital > 0 else 0
        num_trades = len([t for t in trades if t['Type'] == 'SELL' or t['Type'] == 'SELL (Close)'])
        
        # Ensure we have valid returns
        if len(portfolio_returns) == 0:
            portfolio_returns = np.array([0.0])
        
        print(f"\n✅ Backtesting Complete!")
        print(f"  Total Trades: {num_trades}")
        print(f"  Initial Capital: ${capital:,.2f}")
        print(f"  Final Capital: ${equity_curve[-1]:,.2f}")
        print(f"  Total Return: {total_return*100:.2f}%")
        
        backtest_results = {
            'equity_curve': equity_curve,
            'portfolio_returns': portfolio_returns,
            'trades': trades,
            'total_return': total_return,
            'final_capital': float(equity_curve[-1]),
            'num_trades': num_trades,
            'sharpe_ratio': ModelEvaluation.sharpe_ratio(pd.Series(portfolio_returns)) if len(portfolio_returns) > 1 else 0,
            'max_drawdown': ModelEvaluation.max_drawdown(pd.Series(portfolio_returns)) if len(portfolio_returns) > 1 else 0,
            'win_rate': ModelEvaluation.win_rate(pd.Series(portfolio_returns)) if len(portfolio_returns) > 1 else 0,
            'profit_factor': ModelEvaluation.profit_factor(pd.Series(portfolio_returns)) if len(portfolio_returns) > 1 else 1
        }
        
        self.backtest_results = backtest_results
        return backtest_results
    
    def print_backtest_report(self, buy_hold_return=None):
        """
        Print comprehensive backtest report
        
        Parameters:
        -----------
        buy_hold_return : float
            Return of buy-and-hold strategy for comparison
        """
        if self.backtest_results is None:
            print("No backtest results to report")
            return
        
        results = self.backtest_results
        
        print(f"\n{'='*70}")
        print("BACKTEST RESULTS")
        print(f"{'='*70}")
        
        print("\nPortfolio Performance:")
        print(f"  Initial Capital:     ${self.config['BACKTESTING']['initial_capital']:,.2f}")
        print(f"  Final Capital:       ${results['final_capital']:,.2f}")
        print(f"  Total Return:        {results['total_return']:.2%}")
        
        if buy_hold_return is not None:
            outperformance = results['total_return'] - buy_hold_return
            print(f"  Buy & Hold Return:   {buy_hold_return:.2%}")
            print(f"  Outperformance:      {outperformance:.2%}")
        
        print("\nRisk Metrics:")
        print(f"  Sharpe Ratio:        {results['sharpe_ratio']:.4f}")
        print(f"  Max Drawdown:        {results['max_drawdown']:.2%}")
        
        print("\nTrading Statistics:")
        print(f"  Total Trades:        {results['num_trades']}")
        print(f"  Win Rate:            {results['win_rate']:.2%}")
        print(f"  Profit Factor:       {results['profit_factor']:.4f}")
