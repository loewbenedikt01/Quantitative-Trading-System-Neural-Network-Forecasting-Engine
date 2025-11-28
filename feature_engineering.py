"""
Stock Price Prediction - Feature Engineering Module
Comprehensive technical indicator calculation
"""

import numpy as np
import pandas as pd
import talib
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Create technical indicators and features for stock prediction
    """
    
    def __init__(self, config):
        """
        Initialize feature engineer
        
        Parameters:
        -----------
        config : dict
            Configuration with feature parameters
        """
        self.config = config
        self.features_df = None
    
    def rsi(self, prices, period=14):
        """
        Calculate Relative Strength Index (RSI)
        Momentum indicator measuring speed and magnitude of price changes
        Range: 0-100, >70 = overbought, <30 = oversold
        
        Parameters:
        -----------
        prices : numpy.ndarray or pandas.Series
            Closing prices
        period : int
            Period for RSI calculation
            
        Returns:
        --------
        numpy.ndarray
            RSI values
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        
        return talib.RSI(prices, timeperiod=period)
    
    def macd(self, prices, fast=12, slow=26, signal=9):
        """
        Calculate MACD (Moving Average Convergence Divergence)
        Trend-following momentum indicator
        
        Parameters:
        -----------
        prices : numpy.ndarray or pandas.Series
            Closing prices
        fast : int
            Fast EMA period
        slow : int
            Slow EMA period
        signal : int
            Signal line period
            
        Returns:
        --------
        tuple
            (macd_line, signal_line, histogram)
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        
        macd_line, signal_line, histogram = talib.MACD(prices, fastperiod=fast, 
                                                        slowperiod=slow, signalperiod=signal)
        return macd_line, signal_line, histogram
    
    def bollinger_bands(self, prices, period=20, std_dev=2):
        """
        Calculate Bollinger Bands
        Shows support/resistance and volatility
        
        Parameters:
        -----------
        prices : numpy.ndarray or pandas.Series
            Closing prices
        period : int
            SMA period
        std_dev : int
            Standard deviation multiplier
            
        Returns:
        --------
        tuple
            (upper_band, middle_band, lower_band)
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        
        upper, middle, lower = talib.BBANDS(prices, timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev)
        return upper, middle, lower
    
    def atr(self, high, low, close, period=14):
        """
        Calculate Average True Range (ATR)
        Measures market volatility
        
        Parameters:
        -----------
        high : numpy.ndarray or pandas.Series
            High prices
        low : numpy.ndarray or pandas.Series
            Low prices
        close : numpy.ndarray or pandas.Series
            Close prices
        period : int
            ATR period
            
        Returns:
        --------
        numpy.ndarray
            ATR values
        """
        if isinstance(high, pd.Series):
            high = high.values
        if isinstance(low, pd.Series):
            low = low.values
        if isinstance(close, pd.Series):
            close = close.values
        
        return talib.ATR(high, low, close, timeperiod=period)
    
    def sma(self, prices, period):
        """
        Calculate Simple Moving Average (SMA)
        
        Parameters:
        -----------
        prices : numpy.ndarray or pandas.Series
            Prices
        period : int
            SMA period
            
        Returns:
        --------
        numpy.ndarray
            SMA values
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        
        return talib.SMA(prices, timeperiod=period)
    
    def ema(self, prices, period):
        """
        Calculate Exponential Moving Average (EMA)
        
        Parameters:
        -----------
        prices : numpy.ndarray or pandas.Series
            Prices
        period : int
            EMA period
            
        Returns:
        --------
        numpy.ndarray
            EMA values
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        
        return talib.EMA(prices, timeperiod=period)
    
    def roc(self, prices, period=10):
        """
        Calculate Rate of Change (ROC)
        Momentum indicator showing percentage price change
        
        Parameters:
        -----------
        prices : numpy.ndarray or pandas.Series
            Prices
        period : int
            ROC period
            
        Returns:
        --------
        numpy.ndarray
            ROC values
        """
        if isinstance(prices, pd.Series):
            prices = prices.values
        
        return talib.ROC(prices, timeperiod=period)
    
    def stochastic(self, high, low, close, k_period=14, d_period=3):
        """
        Calculate Stochastic Oscillator
        Compares closing price to price range
        Range: 0-100, >80 = overbought, <20 = oversold
        
        Parameters:
        -----------
        high : numpy.ndarray or pandas.Series
            High prices
        low : numpy.ndarray or pandas.Series
            Low prices
        close : numpy.ndarray or pandas.Series
            Close prices
        k_period : int
            K period
        d_period : int
            D period (signal line)
            
        Returns:
        --------
        tuple
            (slowk, slowd) - stochastic K and D values
        """
        if isinstance(high, pd.Series):
            high = high.values
        if isinstance(low, pd.Series):
            low = low.values
        if isinstance(close, pd.Series):
            close = close.values
        
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=k_period, slowk_period=d_period, slowd_period=d_period)
        return slowk, slowd
    
    def adx(self, high, low, close, period=14):
        """
        Calculate Average Directional Index (ADX)
        Measures trend strength
        
        Parameters:
        -----------
        high : numpy.ndarray or pandas.Series
            High prices
        low : numpy.ndarray or pandas.Series
            Low prices
        close : numpy.ndarray or pandas.Series
            Close prices
        period : int
            ADX period
            
        Returns:
        --------
        numpy.ndarray
            ADX values
        """
        if isinstance(high, pd.Series):
            high = high.values
        if isinstance(low, pd.Series):
            low = low.values
        if isinstance(close, pd.Series):
            close = close.values
        
        return talib.ADX(high, low, close, timeperiod=period)
    
    def obv(self, close, volume):
        """
        Calculate On-Balance Volume (OBV)
        Accumulative volume indicator
        
        Parameters:
        -----------
        close : numpy.ndarray or pandas.Series
            Close prices
        volume : numpy.ndarray or pandas.Series
            Volume
            
        Returns:
        --------
        numpy.ndarray
            OBV values
        """
        if isinstance(close, pd.Series):
            close = close.values
        if isinstance(volume, pd.Series):
            volume = volume.values
        
        return talib.OBV(close, volume)
    
    def create_all_features(self, ohlcv_df):
        """
        Create comprehensive feature set from OHLCV data
        
        Parameters:
        -----------
        ohlcv_df : pandas.DataFrame
            DataFrame with columns: Open, High, Low, Close, Volume
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with all technical indicators
        """
        df = ohlcv_df.copy()
        cfg = self.config['FEATURES']
        
        print("\nGenerating technical indicators...")
        
        # Extract price columns
        high = df['High'] if 'High' in df else df['Close']
        low = df['Low'] if 'Low' in df else df['Close']
        close = df['Close']
        volume = df['Volume'] if 'Volume' in df else pd.Series(np.ones(len(df)))
        
        # ===== MOMENTUM INDICATORS =====
        
        # RSI
        df['RSI'] = self.rsi(close, period=cfg['rsi_period'])
        
        # MACD
        macd, signal, histogram = self.macd(close, fast=cfg['macd_fast'], 
                                           slow=cfg['macd_slow'], signal=cfg['macd_signal'])
        df['MACD'] = macd
        df['MACD_Signal'] = signal
        df['MACD_Histogram'] = histogram
        
        # ROC
        df['ROC'] = self.roc(close, period=cfg['roc_period'])
        
        # Stochastic
        slowk, slowd = self.stochastic(high, low, close, k_period=cfg['stoch_k_period'],
                                       d_period=cfg['stoch_d_period'])
        df['Stochastic_K'] = slowk
        df['Stochastic_D'] = slowd
        
        # ===== TREND INDICATORS =====
        
        # Simple Moving Averages
        for period in cfg['sma_periods']:
            df[f'SMA_{period}'] = self.sma(close, period=period)
        
        # Exponential Moving Averages
        for period in cfg['ema_periods']:
            df[f'EMA_{period}'] = self.ema(close, period=period)
        
        # ADX
        df['ADX'] = self.adx(high, low, close, period=cfg['atr_period'])
        
        # ===== VOLATILITY INDICATORS =====
        
        # Bollinger Bands
        upper, middle, lower = self.bollinger_bands(close, period=cfg['bb_period'], 
                                                     std_dev=cfg['bb_std'])
        df['BB_Upper'] = upper
        df['BB_Middle'] = middle
        df['BB_Lower'] = lower
        df['BB_Width'] = upper - lower
        
        # ATR
        df['ATR'] = self.atr(high, low, close, period=cfg['atr_period'])
        
        # ===== VOLUME INDICATORS =====
        
        # OBV
        df['OBV'] = self.obv(close, volume)
        
        # Volume MA
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        
        # ===== PRICE-BASED FEATURES =====
        
        # Price momentum
        df['Price_Momentum_5'] = close.pct_change(periods=5)
        df['Price_Momentum_10'] = close.pct_change(periods=10)
        
        # High-Low range
        df['HL_Range'] = (high - low) / close
        
        # Close to SMA ratio
        df['Close_to_SMA_50'] = close / df['SMA_50']
        
        # ===== RETURN FEATURES =====
        
        # Calculate returns at different periods
        for period in cfg['return_periods']:
            df[f'Return_{period}d'] = close.pct_change(periods=period)
        
        # Log returns
        df['Log_Return'] = np.log(close / close.shift(1))
        
        # ===== LAGGED FEATURES =====
        
        lookback = cfg['lookback_window']
        
        # Lagged returns
        for lag in range(1, min(lookback + 1, 11)):  # Last 10 days
            df[f'Return_Lag_{lag}'] = df['Log_Return'].shift(lag)
        
        # Lagged close prices (normalized)
        for lag in range(1, 6):  # Last 5 days
            df[f'Close_Lag_{lag}'] = close.pct_change(periods=lag)
        
        # Lagged volatility
        df['Volatility_20'] = close.pct_change().rolling(window=20).std()
        df['Volatility_Lag_1'] = df['Volatility_20'].shift(1)
        
        # ===== DERIVED FEATURES =====
        
        # Volatility-adjusted returns
        df['Return_Volatility_Ratio'] = df['Log_Return'] / df['Volatility_20']
        
        # RSI normalized
        df['RSI_Normalized'] = df['RSI'] / 100
        
        # MACD normalized
        df['MACD_Normalized'] = df['MACD_Histogram'] / close
        
        # Drop NaN rows created by indicators
        df = df.dropna()
        
        feature_count = len([col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']])
        print(f"✓ Created {feature_count} technical features")
        
        self.features_df = df
        return df
    
    def get_feature_importance_baseline(self, feature_names):
        """
        Return baseline feature importance based on domain knowledge
        Useful for understanding which features matter most
        
        Parameters:
        -----------
        feature_names : list
            Names of features
            
        Returns:
        --------
        dict
            Feature importance scores (0-1)
        """
        importance = {}
        
        high_importance = ['RSI', 'MACD', 'ADX', 'ATR', 'BB_Width', 
                          'Return_Volatility_Ratio', 'Close_to_SMA_50']
        medium_importance = ['Stochastic_K', 'ROC', 'OBV', 'Volatility_20',
                           'Price_Momentum_5', 'Price_Momentum_10']
        
        for feature in feature_names:
            if any(h in feature for h in high_importance):
                importance[feature] = 0.8
            elif any(m in feature for m in medium_importance):
                importance[feature] = 0.5
            else:
                importance[feature] = 0.3
        
        return importance
