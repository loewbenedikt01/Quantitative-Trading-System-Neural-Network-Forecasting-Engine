"""
Stock Price Prediction - Neural Network Models
Multiple deep learning architectures for stock price forecasting
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential, Model
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l1, l2
import warnings
warnings.filterwarnings('ignore')


class NeuralNetworkModels:
    """
    Collection of neural network models for stock price prediction
    """
    
    def __init__(self, config):
        """
        Initialize neural network models
        
        Parameters:
        -----------
        config : dict
            Configuration with model parameters
        """
        self.config = config
        self.models = {}
        self.histories = {}
    
    def get_optimizer(self, learning_rate=None):
        """
        Get optimizer based on configuration
        
        Parameters:
        -----------
        learning_rate : float
            Learning rate for optimizer
            
        Returns:
        --------
        tensorflow optimizer
        """
        if learning_rate is None:
            learning_rate = self.config['TRAINING']['learning_rate']
        
        optimizer_name = self.config['TRAINING'].get('optimizer', 'adam')
        
        if optimizer_name == 'adam':
            return Adam(learning_rate=learning_rate)
        elif optimizer_name == 'rmsprop':
            return RMSprop(learning_rate=learning_rate)
        elif optimizer_name == 'sgd':
            return SGD(learning_rate=learning_rate)
        else:
            return Adam(learning_rate=learning_rate)
    
    def get_callbacks(self):
        """
        Create callbacks for model training
        
        Returns:
        --------
        list
            List of callbacks
        """
        callbacks = []
        
        # Early stopping
        if self.config['TRAINING']['early_stopping']['enabled']:
            early_stop = EarlyStopping(
                monitor=self.config['TRAINING']['early_stopping']['monitor'],
                patience=self.config['TRAINING']['early_stopping']['patience'],
                restore_best_weights=self.config['TRAINING']['early_stopping']['restore_best']
            )
            callbacks.append(early_stop)
        
        # Learning rate reduction
        if self.config['TRAINING']['reduce_lr']['enabled']:
            reduce_lr = ReduceLROnPlateau(
                factor=self.config['TRAINING']['reduce_lr']['factor'],
                patience=self.config['TRAINING']['reduce_lr']['patience'],
                min_lr=self.config['TRAINING']['reduce_lr']['min_lr']
            )
            callbacks.append(reduce_lr)
        
        return callbacks
    
    def lstm_model(self, input_shape):
        """
        Build LSTM model for stock prediction
        
        Long Short-Term Memory networks are excellent for time series
        - Can capture long-term dependencies
        - Handles variable-length sequences
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (sequence_length, num_features)
            
        Returns:
        --------
        keras.Sequential
            Compiled LSTM model
        """
        print("\nBuilding LSTM Model...")
        
        model = Sequential()
        cfg = self.config['MODEL']['LSTM']
        
        # LSTM layers
        for i, layer_cfg in enumerate(cfg['layers']):
            return_sequences = i < len(cfg['layers']) - 1  # Return sequences for all but last LSTM layer
            
            model.add(layers.LSTM(
                units=layer_cfg['units'],
                return_sequences=return_sequences,
                input_shape=input_shape if i == 0 else None,
                dropout=layer_cfg.get('dropout', 0.2),
                recurrent_dropout=layer_cfg.get('recurrent_dropout', 0.2),
                activation='relu',
                kernel_regularizer=l2(0.001)
            ))
        
        # Dense layers
        for layer_cfg in cfg.get('dense_layers', []):
            model.add(layers.Dense(
                units=layer_cfg['units'],
                activation=layer_cfg.get('activation', 'relu'),
                kernel_regularizer=l2(0.001)
            ))
            model.add(layers.Dropout(layer_cfg.get('dropout', 0.2)))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))  # Linear for regression
        
        # Compile
        model.compile(
            optimizer=self.get_optimizer(),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        print(f"✓ LSTM Model created")
        print(f"  Parameters: {model.count_params():,}")
        
        return model
    
    def gru_model(self, input_shape):
        """
        Build GRU model for stock prediction
        
        Gated Recurrent Unit - similar to LSTM but with fewer parameters
        - Faster training than LSTM
        - Good for shorter sequences
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (sequence_length, num_features)
            
        Returns:
        --------
        keras.Sequential
            Compiled GRU model
        """
        print("\nBuilding GRU Model...")
        
        model = Sequential()
        cfg = self.config['MODEL']['GRU']
        
        # GRU layers
        for i, layer_cfg in enumerate(cfg['layers']):
            return_sequences = i < len(cfg['layers']) - 1
            
            model.add(layers.GRU(
                units=layer_cfg['units'],
                return_sequences=return_sequences,
                input_shape=input_shape if i == 0 else None,
                dropout=layer_cfg.get('dropout', 0.2),
                recurrent_dropout=layer_cfg.get('recurrent_dropout', 0.2),
                activation='relu',
                kernel_regularizer=l2(0.001)
            ))
        
        # Dense layers
        for layer_cfg in cfg.get('dense_layers', []):
            model.add(layers.Dense(
                units=layer_cfg['units'],
                activation=layer_cfg.get('activation', 'relu'),
                kernel_regularizer=l2(0.001)
            ))
            model.add(layers.Dropout(layer_cfg.get('dropout', 0.2)))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))
        
        # Compile
        model.compile(
            optimizer=self.get_optimizer(),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        print(f"✓ GRU Model created")
        print(f"  Parameters: {model.count_params():,}")
        
        return model
    
    def bidirectional_lstm_model(self, input_shape):
        """
        Build Bidirectional LSTM model
        
        Reads sequence in both directions - forward and backward
        - Can capture patterns from future context
        - Better for non-causal scenarios
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (sequence_length, num_features)
            
        Returns:
        --------
        keras.Sequential
            Compiled Bidirectional LSTM model
        """
        print("\nBuilding Bidirectional LSTM Model...")
        
        model = Sequential()
        cfg = self.config['MODEL']['BIDIRECTIONAL_LSTM']
        
        # Bidirectional LSTM layers
        for i, layer_cfg in enumerate(cfg.get('layers', [])):
            model.add(layers.Bidirectional(
                layers.LSTM(
                    units=layer_cfg['units'],
                    return_sequences=i < len(cfg['layers']) - 1,
                    dropout=layer_cfg.get('dropout', 0.2),
                    recurrent_dropout=layer_cfg.get('recurrent_dropout', 0.1),
                    activation='relu',
                    kernel_regularizer=l2(0.001)
                ),
                input_shape=input_shape if i == 0 else None
            ))
        
        # Dense layers
        for layer_cfg in cfg.get('dense_layers', []):
            model.add(layers.Dense(
                units=layer_cfg['units'],
                activation=layer_cfg.get('activation', 'relu'),
                kernel_regularizer=l2(0.001)
            ))
            model.add(layers.Dropout(layer_cfg.get('dropout', 0.2)))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))
        
        # Compile
        model.compile(
            optimizer=self.get_optimizer(),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        print(f"✓ Bidirectional LSTM Model created")
        print(f"  Parameters: {model.count_params():,}")
        
        return model
    
    def cnn_lstm_model(self, input_shape):
        """
        Build CNN-LSTM hybrid model
        
        Combines Convolutional Neural Networks with LSTM
        - CNN extracts local features
        - LSTM captures temporal dependencies
        - Good for capturing both spatial and temporal patterns
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (sequence_length, num_features)
            
        Returns:
        --------
        keras.Sequential
            Compiled CNN-LSTM model
        """
        print("\nBuilding CNN-LSTM Hybrid Model...")
        
        cfg = self.config['MODEL']['CNN_LSTM']
        
        # Build model
        model = Sequential()
        
        # CNN layers
        cnn_filters = cfg.get('cnn_filters', [64, 32])
        cnn_kernel = cfg.get('cnn_kernel_size', 3)
        
        for i, filters in enumerate(cnn_filters):
            model.add(layers.Conv1D(
                filters=filters,
                kernel_size=cnn_kernel,
                activation='relu',
                padding='same',
                input_shape=input_shape if i == 0 else None
            ))
            model.add(layers.Dropout(0.2))
            model.add(layers.BatchNormalization())
        
        # LSTM layer
        model.add(layers.LSTM(
            units=cfg.get('lstm_units', 128),
            activation='relu',
            dropout=cfg.get('lstm_dropout', 0.2),
            recurrent_dropout=cfg.get('lstm_recurrent_dropout', 0.1),
            kernel_regularizer=l2(0.001)
        ))
        
        # Dense layers
        model.add(layers.Dense(64, activation='relu', kernel_regularizer=l2(0.001)))
        model.add(layers.Dropout(0.2))
        model.add(layers.Dense(32, activation='relu', kernel_regularizer=l2(0.001)))
        model.add(layers.Dropout(0.1))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))
        
        # Compile
        model.compile(
            optimizer=self.get_optimizer(),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        print(f"✓ CNN-LSTM Model created")
        print(f"  Parameters: {model.count_params():,}")
        
        return model
    
    def ensemble_model(self, input_shape):
        """
        Build ensemble model combining multiple architectures
        
        Uses functional API to create ensemble of different models
        - Combines LSTM, GRU, and dense networks
        - Better generalization through model averaging
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape (sequence_length, num_features)
            
        Returns:
        --------
        keras.Model
            Compiled ensemble model
        """
        print("\nBuilding Ensemble Model...")
        
        inputs = layers.Input(shape=input_shape)
        
        # LSTM branch
        lstm_branch = layers.LSTM(64, return_sequences=False, dropout=0.2,
                                  activation='relu')(inputs)
        lstm_branch = layers.Dense(32, activation='relu')(lstm_branch)
        
        # GRU branch
        gru_branch = layers.GRU(64, return_sequences=False, dropout=0.2,
                               activation='relu')(inputs)
        gru_branch = layers.Dense(32, activation='relu')(gru_branch)
        
        # CNN branch
        cnn_branch = layers.Conv1D(32, 3, activation='relu', padding='same')(inputs)
        cnn_branch = layers.GlobalAveragePooling1D()(cnn_branch)
        cnn_branch = layers.Dense(32, activation='relu')(cnn_branch)
        
        # Concatenate all branches
        concatenated = layers.Concatenate()([lstm_branch, gru_branch, cnn_branch])
        
        # Dense layers
        dense = layers.Dense(128, activation='relu')(concatenated)
        dense = layers.Dropout(0.2)(dense)
        dense = layers.Dense(64, activation='relu')(dense)
        dense = layers.Dropout(0.1)(dense)
        
        # Output
        outputs = layers.Dense(1, activation='linear')(dense)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=self.get_optimizer(),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        print(f"✓ Ensemble Model created")
        print(f"  Parameters: {model.count_params():,}")
        
        return model
    
    def train_model(self, model, X_train, y_train, X_valid=None, y_valid=None, 
                   model_name='model', verbose=1):
        """
        Train neural network model
        
        Parameters:
        -----------
        model : keras.Model
            Model to train
        X_train : numpy.ndarray
            Training features
        y_train : numpy.ndarray
            Training targets
        X_valid : numpy.ndarray
            Validation features (optional)
        y_valid : numpy.ndarray
            Validation targets (optional)
        model_name : str
            Name for storing history
        verbose : int
            Verbosity level for training output
            
        Returns:
        --------
        history
            Training history object
        """
        print(f"\n{'='*70}")
        print(f"Training {model_name}...")
        print(f"{'='*70}")
        
        callbacks = self.get_callbacks()
        
        if X_valid is not None and y_valid is not None:
            validation_data = (X_valid, y_valid)
        else:
            validation_data = None
        
        history = model.fit(
            X_train, y_train,
            epochs=self.config['TRAINING']['epochs'],
            batch_size=self.config['TRAINING']['batch_size'],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )
        
        self.histories[model_name] = history
        
        print(f"\n✓ {model_name} training complete")
        if validation_data:
            print(f"  Final Training Loss: {history.history['loss'][-1]:.6f}")
            print(f"  Final Validation Loss: {history.history['val_loss'][-1]:.6f}")
        
        return history
    
    def build_all_models(self, input_shape):
        """
        Build all configured models
        
        Parameters:
        -----------
        input_shape : tuple
            Input shape for models
            
        Returns:
        --------
        dict
            Dictionary of all models
        """
        models = {}
        
        if self.config['MODEL']['LSTM']['enabled']:
            models['LSTM'] = self.lstm_model(input_shape)
        
        if self.config['MODEL']['GRU']['enabled']:
            models['GRU'] = self.gru_model(input_shape)
        
        if self.config['MODEL']['BIDIRECTIONAL_LSTM']['enabled']:
            models['Bidirectional_LSTM'] = self.bidirectional_lstm_model(input_shape)
        
        if self.config['MODEL']['CNN_LSTM']['enabled']:
            models['CNN_LSTM'] = self.cnn_lstm_model(input_shape)
        
        self.models = models
        return models
    
    def get_model(self, model_name):
        """
        Get a specific model
        
        Parameters:
        -----------
        model_name : str
            Name of model
            
        Returns:
        --------
        keras.Model
        """
        return self.models.get(model_name)
    
    def save_model(self, model_name, filepath):
        """
        Save model to file
        
        Parameters:
        -----------
        model_name : str
            Name of model
        filepath : str
            Path to save model
        """
        model = self.get_model(model_name)
        if model:
            model.save(filepath)
            print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load saved model
        
        Parameters:
        -----------
        filepath : str
            Path to saved model
            
        Returns:
        --------
        keras.Model
            Loaded model
        """
        return keras.models.load_model(filepath)
