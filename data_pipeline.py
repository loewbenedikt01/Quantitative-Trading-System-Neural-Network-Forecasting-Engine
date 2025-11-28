"""
Stock Price Prediction - Data Pipeline Module
Handles data loading, cleaning, preprocessing, and normalization
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPipeline:
    """
    Complete data pipeline for stock price prediction
    Handles loading, cleaning, preprocessing, and normalization
    """
    
    def __init__(self, config):
        """
        Initialize data pipeline
        
        Parameters:
        -----------
        config : dict
            Configuration dictionary with data and preprocessing settings
        """
        self.config = config
        self.data_raw = None
        self.data_processed = None
        self.scalers = {}
        self.feature_columns = None
        self.target_column = None
        
    def load_stock_data(self, tickers=None, start_date=None, end_date=None):
        """
        Download stock data from Yahoo Finance
        
        Parameters:
        -----------
        tickers : list
            List of stock tickers
        start_date : str
            Start date in format 'YYYY-MM-DD'
        end_date : str
            End date in format 'YYYY-MM-DD'
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with stock data for all tickers
        """
        if tickers is None:
            tickers = self.config['DATA']['tickers']
        if start_date is None:
            start_date = self.config['DATA']['start_date']
        if end_date is None:
            end_date = self.config['DATA']['end_date']
        
        print(f"Downloading data for {tickers} from {start_date} to {end_date}...")
        
        try:
            data = yf.download(tickers, start=start_date, end=end_date, progress=False)
            
            # Handle single ticker case
            if len(tickers) == 1:
                data.columns = pd.MultiIndex.from_product([data.columns, tickers])
            
            print(f"✓ Downloaded {len(data)} trading days of data")
            self.data_raw = data
            return data
            
        except Exception as e:
            print(f"✗ Error downloading data: {e}")
            raise
    
    def clean_data(self, df=None):
        """
        Clean stock data - handle missing values, duplicates, etc.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Data to clean (if None, uses self.data_raw)
            
        Returns:
        --------
        pandas.DataFrame
            Cleaned data
        """
        if df is None:
            df = self.data_raw.copy()
        else:
            df = df.copy()
        
        print("\nCleaning data...")
        
        initial_rows = len(df)
        
        # Simply drop rows with ANY NaN values
        df = df.dropna()
        
        removed_rows = initial_rows - len(df)
        print(f"✓ Removed {removed_rows} rows with missing values")
        print(f"✓ Final dataset: {len(df)} trading days")
        
        return df
    
    def extract_closes(self, df=None):
        """
        Extract closing prices from multi-ticker data
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Raw data with multi-index columns
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with closing prices for each ticker
        """
        if df is None:
            df = self.data_raw
        
        tickers = self.config['DATA']['tickers']
        
        print(f"\nExtracting closes from data with columns: {df.columns.tolist()[:5]}...")
        
        if isinstance(df.columns, pd.MultiIndex):
            # MultiIndex: (OHLCV, Ticker)
            try:
                closes = pd.concat([df[('Close', ticker)] for ticker in tickers], axis=1)
                closes.columns = tickers
            except KeyError:
                # Try alternative: (Ticker, OHLCV)
                closes = pd.concat([df[(ticker, 'Close')] for ticker in tickers], axis=1)
                closes.columns = tickers
        else:
            # Single ticker case
            closes = df[['Close']].copy()
            if len(tickers) > 0:
                closes.columns = [tickers[0]]
        
        print(f"✓ Extracted closes: shape = {closes.shape}")
        
        return closes
    
    def calculate_returns(self, df):
        """
        Calculate daily returns from closing prices
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame with closing prices
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with daily returns
        """
        returns = df.pct_change().dropna()
        return returns
    
    def create_sequences(self, data, sequence_length=20):
        """
        Create sequences for neural network input
        Transform 1D time series into 2D sequences
        
        Parameters:
        -----------
        data : numpy.ndarray
            Input data (time steps x features)
        sequence_length : int
            Length of each sequence
            
        Returns:
        --------
        tuple
            (sequences, targets) - sequences of shape (n_samples, seq_len, n_features)
                                  targets of shape (n_samples,)
        """
        X = []
        y = []
        
        for i in range(len(data) - sequence_length):
            X.append(data[i:i + sequence_length])
            y.append(data[i + sequence_length, 0])  # First column is target
        
        X = np.array(X)
        y = np.array(y)
        
        return X, y
    
    def normalize_data(self, data, method='minmax', fit_scaler=True, scaler_name='main'):
        """
        Normalize data using MinMax or Standard scaling
        
        Parameters:
        -----------
        data : numpy.ndarray or pandas.DataFrame
            Data to normalize
        method : str
            'minmax' or 'standard'
        fit_scaler : bool
            If True, fit scaler on data. If False, use existing scaler
        scaler_name : str
            Name to store scaler
            
        Returns:
        --------
        numpy.ndarray
            Normalized data
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        if method == 'minmax':
            scaler = MinMaxScaler(feature_range=(0, 1))
        elif method == 'standard':
            scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        if fit_scaler:
            data_normalized = scaler.fit_transform(data)
            self.scalers[scaler_name] = scaler
        else:
            if scaler_name not in self.scalers:
                raise ValueError(f"Scaler '{scaler_name}' not found. Fit it first.")
            data_normalized = self.scalers[scaler_name].transform(data)
        
        return data_normalized
    
    def inverse_transform(self, data, scaler_name='main'):
        """
        Inverse transform normalized data back to original scale
        
        Parameters:
        -----------
        data : numpy.ndarray
            Normalized data
        scaler_name : str
            Name of scaler to use
            
        Returns:
        --------
        numpy.ndarray
            Data in original scale
        """
        if scaler_name not in self.scalers:
            raise ValueError(f"Scaler '{scaler_name}' not found")
        
        return self.scalers[scaler_name].inverse_transform(data)
    
    def split_train_test_valid(self, X, y, test_size=0.15, valid_size=0.15):
        """
        Split data into train, validation, and test sets
        IMPORTANT: Uses chronological split (not random) for time series
        
        Parameters:
        -----------
        X : numpy.ndarray
            Feature data
        y : numpy.ndarray
            Target data
        test_size : float
            Proportion of data for test set
        valid_size : float
            Proportion of remaining data for validation set
            
        Returns:
        --------
        dict
            Dictionary with X_train, X_valid, X_test, y_train, y_valid, y_test
        """
        n_samples = len(X)
        test_idx = int(n_samples * (1 - test_size))
        valid_idx = int(test_idx * (1 - valid_size))
        
        X_train = X[:valid_idx]
        y_train = y[:valid_idx]
        
        X_valid = X[valid_idx:test_idx]
        y_valid = y[valid_idx:test_idx]
        
        X_test = X[test_idx:]
        y_test = y[test_idx:]
        
        print(f"\n✓ Data split:")
        print(f"  Train: {len(X_train)} samples ({100*len(X_train)/n_samples:.1f}%)")
        print(f"  Valid: {len(X_valid)} samples ({100*len(X_valid)/n_samples:.1f}%)")
        print(f"  Test:  {len(X_test)} samples ({100*len(X_test)/n_samples:.1f}%)")
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_valid': X_valid,
            'y_valid': y_valid,
            'X_test': X_test,
            'y_test': y_test
        }
    
    def walk_forward_validation(self, X, y, window_size=252, step_size=20):
        """
        Create walk-forward validation sets for time series
        More realistic for backtesting than single train-test split
        
        Parameters:
        -----------
        X : numpy.ndarray
            Feature data
        y : numpy.ndarray
            Target data
        window_size : int
            Size of training window (in samples)
        step_size : int
            How many samples to step forward for next fold
            
        Yields:
        -------
        tuple
            (X_train, y_train, X_test, y_test, test_start_idx, test_end_idx)
        """
        n_samples = len(X)
        
        for test_start in range(window_size, n_samples - step_size, step_size):
            test_end = min(test_start + step_size, n_samples)
            
            X_train = X[:test_start]
            y_train = y[:test_start]
            X_test = X[test_start:test_end]
            y_test = y[test_start:test_end]
            
            yield X_train, y_train, X_test, y_test, test_start, test_end
    
    def prepare_pipeline(self, tickers=None):
        """
        Complete pipeline: load, clean, extract, normalize, create sequences
        
        Parameters:
        -----------
        tickers : list
            List of stock tickers (if None, uses config)
            
        Returns:
        --------
        dict
            Dictionary with processed data and split sets
        """
        # Load data
        self.load_stock_data(tickers=tickers)
        
        # Clean data
        data_clean = self.clean_data()
        
        # Extract closing prices
        closes = self.extract_closes(data_clean)
        
        print(f"Closes shape: {closes.shape}")
        
        # Calculate returns
        returns = self.calculate_returns(closes)
        
        print(f"Returns shape: {returns.shape}")
        
        # Use returns as features
        data_features = returns.copy()
        data_features.columns = [f"{ticker}_return" for ticker in data_features.columns]
        
        # Check if we have data
        if len(data_features) == 0:
            print("ERROR: No data after returns calculation!")
            print(f"Closes had {len(closes)} rows")
            print(f"Returns has {len(returns)} rows")
            raise ValueError("Data pipeline produced empty dataset")
        
        # Remove any remaining NaN
        data_features = data_features.dropna()
        
        print(f"Features shape after dropna: {data_features.shape}")
        
        if len(data_features) == 0:
            raise ValueError("All data was removed during cleaning!")
        
        # Normalize data
        data_normalized = self.normalize_data(
            data_features.values,
            method=self.config['PREPROCESSING']['normalization'],
            fit_scaler=True
        )
        
        # Create sequences
        sequence_length = self.config['MODEL']['sequence_length']
        X, y = self.create_sequences(data_normalized, sequence_length=sequence_length)
        
        print(f"\n✓ Created sequences: X.shape = {X.shape}, y.shape = {y.shape}")
        
        # Split data
        splits = self.split_train_test_valid(
            X, y,
            test_size=1 - self.config['PREPROCESSING']['train_test_split'],
            valid_size=self.config['PREPROCESSING']['validation_split']
        )
        
        self.data_processed = {
            'X': X,
            'y': y,
            'closes': closes,
            'returns': returns,
            'data_normalized': data_normalized,
            **splits
        }
        
        return self.data_processed
