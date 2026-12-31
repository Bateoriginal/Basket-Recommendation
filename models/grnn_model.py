"""
GRNN model implementation for basket prediction.

This module implements the Graph Recurrent Neural Network (GRNN) which extends
MITGNN with sequential modeling capabilities using LSTM/GRU components for
temporal basket prediction.
"""

import logging
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .mitgnn_model import MITGNNModel
from .components import SequentialEncoder
from utils.config import Config


logger = logging.getLogger(__name__)


class GRNNModel(MITGNNModel):
    """
    Graph Recurrent Neural Network for basket prediction.
    
    GRNN extends MITGNN by adding sequential modeling through RNN components,
    allowing the model to capture temporal patterns in user shopping behavior.
    """
    
    def __init__(self, config: Config, data_config: Dict[str, Any]):
        """
        Initialize GRNN model.
        
        Args:
            config: Global configuration object
            data_config: Data configuration from data module
        """
        # Set GRNN-specific parameters BEFORE calling parent constructor
        # This is needed because parent calls _init_variant_components()
        if config.model.grnn:
            self.rnn_hidden_dim = config.model.grnn.rnn_hidden_dim
            self.rnn_num_layers = config.model.grnn.rnn_num_layers
            self.sequence_max_length = config.model.grnn.sequence_max_length
            self.rnn_type = config.model.grnn.rnn_type
            self.sequential_weight = config.model.grnn.sequential_weight
        else:
            # Default values if no GRNN config provided
            self.rnn_hidden_dim = 64
            self.rnn_num_layers = 1
            self.sequence_max_length = 10
            self.rnn_type = 'LSTM'
            self.sequential_weight = 1.0
        
        # Initialize MITGNN after setting GRNN attributes
        super(GRNNModel, self).__init__(config, data_config)
        
        # Customer -> basket IDs in time order (training data only)
        self.user_baskets = data_config.get('user_baskets', {})
        
        logger.info(f"GRNN initialized with {self.rnn_type} RNN, hidden_dim={self.rnn_hidden_dim}")
    
    def _init_variant_components(self) -> None:
        """Initialize GRNN-specific components."""
        # First initialize MITGNN components
        super()._init_variant_components()
        
        # Add sequential components
        self._init_sequential_components()
        
        # Modify prediction layers to incorporate sequential information
        self._init_grnn_prediction_layers()
        
        logger.info("GRNN components initialized")
    
    def _init_sequential_components(self) -> None:
        """Initialize sequential processing components."""
        final_dim = self.layer_sizes[-1] if self.layer_sizes else self.embed_size
        
        # Sequential encoder for basket sequences
        self.basket_sequential_encoder = SequentialEncoder(
            input_dim=final_dim,
            hidden_dim=self.rnn_hidden_dim,
            num_layers=self.rnn_num_layers,
            rnn_type=self.rnn_type,
            bidirectional=False,
            dropout=self.dropout
        )
        
        # Sequential encoder for user-basket interaction sequences
        self.user_sequential_encoder = SequentialEncoder(
            input_dim=final_dim * 2,  # user + basket concatenated
            hidden_dim=self.rnn_hidden_dim,
            num_layers=self.rnn_num_layers,
            rnn_type=self.rnn_type,
            bidirectional=False,
            dropout=self.dropout
        )
        
        # Sequence fusion layer - FIXED: SequentialEncoder output dimension varies by hidden_dim
        # For the actual SequentialEncoder implementation, we need to check the real output dimension
        # Empirically: with hidden_dim=64, output is [batch, 64], not [batch, 128]
        actual_rnn_output_dim = self.rnn_hidden_dim  # SequentialEncoder returns hidden_dim (not 2*hidden_dim)
        self.sequence_fusion = nn.Sequential(
            nn.Linear(final_dim + actual_rnn_output_dim, final_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
        
        logger.info("Sequential components initialized")
    
    def _init_grnn_prediction_layers(self) -> None:
        """Initialize GRNN-specific prediction layers."""
        final_dim = self.layer_sizes[-1] if self.layer_sizes else self.embed_size
        
        # Enhanced prediction layers that incorporate sequential information
        self.grnn_prediction_layers = nn.Sequential(
            nn.Linear(final_dim * 4, final_dim * 2),  # user + basket + item + sequential
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_dim * 2, final_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_dim, 1)
        )
        
        # Attention layer for combining graph and sequential representations
        self.graph_seq_attention = nn.Sequential(
            nn.Linear(final_dim * 2, final_dim),
            nn.ReLU(),
            nn.Linear(final_dim, 2),
            nn.Softmax(dim=-1)
        )
        
        logger.info("GRNN prediction layers initialized")
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass of GRNN model.
        
        Unlike MITGNN, GRNN uses RNN-processed embeddings for basket attention.
        This matches the original TensorFlow implementation where GRNN uses
        rnn_outputs_pooled instead of raw user embeddings.
        
        Args:
            batch: Input batch containing user_id, basket_id, item_id, etc.
            
        Returns:
            Dictionary containing predictions and auxiliary outputs
        """
        # Get enhanced embeddings from graph convolution (inherited from MITGNN)
        enhanced_embeddings = self._apply_graph_convolution()
        
        # Extract user, basket, and item embeddings
        user_ids = batch['user_id']
        basket_ids = batch['basket_id'] 
        item_ids = batch['item_id']
        neg_item_ids = batch.get('neg_item_id')  # For BPR loss
        
        user_emb = enhanced_embeddings['user'][user_ids]
        basket_emb = enhanced_embeddings['basket'][basket_ids]
        item_emb = enhanced_embeddings['item'][item_ids]
        
        # Apply intent-aware basket representation (from MITGNN)
        intent_basket_emb = self._compute_intent_basket_representation(basket_emb, user_emb)
        
        # CRITICAL FIX: Extract sequential information and create RNN-processed basket attention
        sequential_features = self._compute_sequential_features(batch, enhanced_embeddings)
        
        if sequential_features is not None:
            # Combine graph and sequential information for basket representation
            enhanced_basket_emb = self.sequence_fusion(
                torch.cat([intent_basket_emb, sequential_features], dim=-1)
            )
            
            # Compute attention weights for graph vs sequential representations
            combined_repr = torch.cat([intent_basket_emb, enhanced_basket_emb], dim=-1)
            attention_weights = self.graph_seq_attention(combined_repr)
            
            # Weighted combination (this becomes our basket attention embeddings)
            graph_weight = attention_weights[:, 0:1]
            seq_weight = attention_weights[:, 1:2]
            
            # GRNN basket attention: RNN-enhanced embeddings (not raw user embeddings!)
            basket_att_emb = (graph_weight * intent_basket_emb + seq_weight * enhanced_basket_emb)
        else:
            # Fallback to intent-aware basket embeddings
            basket_att_emb = intent_basket_emb
            # FIXED: Match the actual SequentialEncoder output dimension
            actual_rnn_output_dim = self.rnn_hidden_dim  # SequentialEncoder returns hidden_dim (not 2*hidden_dim)
            sequential_features = torch.zeros(user_emb.size(0), actual_rnn_output_dim, device=user_emb.device)
        
        # Use dot product prediction with RNN-processed basket attention
        # This matches the TensorFlow implementation: batch_ratings = matmul(b_at_embeddings, pos_i_g_embeddings^T)
        predictions = torch.sum(basket_att_emb * item_emb, dim=-1)
        
        # Prepare output
        output = {
            'predictions': predictions,
            'logits': predictions,
            'user_embeddings': user_emb,
            'basket_embeddings': basket_emb,
            'item_embeddings': item_emb,
            'enhanced_embeddings': enhanced_embeddings,
            'sequential_features': sequential_features,
            'basket_att_embeddings': basket_att_emb  # GRNN-specific: RNN-processed basket attention
        }
        
        # For BPR loss, also compute negative scores if negative items are provided
        if neg_item_ids is not None:
            enhanced_neg_item_emb = enhanced_embeddings['item'][neg_item_ids]
            neg_predictions = torch.sum(basket_att_emb * enhanced_neg_item_emb, dim=-1)
            output['pos_scores'] = predictions
            output['neg_scores'] = neg_predictions
            output['neg_item_embeddings'] = enhanced_neg_item_emb
        
        return output
    
    def _baskets_before(self, user_id: int, basket_id: int) -> List[int]:
        """The customer's most recent baskets before `basket_id` (all of them if it is a new basket)."""
        history = self.user_baskets.get(user_id, [])
        if basket_id in history:
            history = history[:history.index(basket_id)]
        return history[-self.sequence_max_length:]
    
    def _compute_sequential_features(self, batch: Dict[str, torch.Tensor],
                                     enhanced_embeddings: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Run the RNN over each customer's earlier baskets. Used for both training and scoring.
        
        Args:
            batch: Batch containing user_id and basket_id
            enhanced_embeddings: Embeddings from graph convolution
            
        Returns:
            Sequential features [batch_size, embed_size]
        """
        user_embeddings = enhanced_embeddings['user'][batch['user_id']]
        sequences = []
        for user_emb, user_id, basket_id in zip(
            user_embeddings, batch['user_id'].tolist(), batch['basket_id'].tolist()
        ):
            baskets = self._baskets_before(user_id, basket_id)
            if baskets:
                # Combine user and basket embeddings to represent user state at each timestep
                sequences.append(0.6 * user_emb + 0.4 * enhanced_embeddings['basket'][baskets])
            else:
                # First basket: there is no history, so use the customer alone
                sequences.append(user_emb.unsqueeze(0))
        
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        return self._process_sequences(nn.utils.rnn.pad_sequence(sequences, batch_first=True), lengths)
    
    def _process_sequences(self, sequences: torch.Tensor, seq_lengths: torch.Tensor) -> torch.Tensor:
        """
        Process sequences through RNN.
        
        Args:
            sequences: Sequence data [batch_size, max_seq_len, feature_dim]
            seq_lengths: Actual sequence lengths [batch_size]
            
        Returns:
            Sequential features [batch_size, hidden_dim]
        """
        # Process sequences through basket sequential encoder
        seq_outputs, final_hidden = self.basket_sequential_encoder(sequences, seq_lengths)
        
        return final_hidden  # [batch_size, hidden_dim]
    
    def get_all_item_scores(self, user_ids: torch.Tensor, basket_ids: torch.Tensor) -> torch.Tensor:
        """
        Get prediction scores for all items with sequential modeling.
        
        FIXED: Uses the same basket attention mechanism as forward pass.
        This matches TensorFlow: batch_ratings = matmul(b_at_embeddings, pos_i_g_embeddings^T)
        
        Args:
            user_ids: User IDs [batch_size]
            basket_ids: Basket IDs [batch_size]
            
        Returns:
            Scores for all items [batch_size, n_items]
        """
        # Create a mock batch for sequential processing
        batch = {
            'user_id': user_ids,
            'basket_id': basket_ids,
            'item_id': torch.zeros_like(user_ids)  # Dummy item IDs
        }
        
        # Get enhanced embeddings
        enhanced_embeddings = self._apply_graph_convolution()
        
        # Get user and basket embeddings
        user_emb = enhanced_embeddings['user'][user_ids]
        basket_emb = enhanced_embeddings['basket'][basket_ids]
        
        # Apply intent-aware basket representation (from MITGNN)
        intent_basket_emb = self._compute_intent_basket_representation(basket_emb, user_emb)
        
        # Compute sequential features (same as forward pass)
        sequential_features = self._compute_sequential_features(batch, enhanced_embeddings)
        
        if sequential_features is not None:
            # Enhance basket representation with sequential information
            enhanced_basket_emb = self.sequence_fusion(
                torch.cat([intent_basket_emb, sequential_features], dim=-1)
            )
            
            # Combine representations with attention
            combined_repr = torch.cat([intent_basket_emb, enhanced_basket_emb], dim=-1)
            attention_weights = self.graph_seq_attention(combined_repr)
            
            graph_weight = attention_weights[:, 0:1]
            seq_weight = attention_weights[:, 1:2]
            
            # GRNN basket attention: RNN-enhanced embeddings (same as forward pass)
            basket_att_emb = (graph_weight * intent_basket_emb + seq_weight * enhanced_basket_emb)
        else:
            # Fallback to intent-aware basket embeddings
            basket_att_emb = intent_basket_emb
        
        # Get all item embeddings
        all_item_emb = enhanced_embeddings['item']  # [n_items, embed_size]
        
        # FIXED: Use dot product like TensorFlow implementation
        # batch_ratings = tf.matmul(b_at_embeddings, pos_i_g_embeddings, transpose_b=True)
        # [batch_size, embed_size] @ [embed_size, n_items] = [batch_size, n_items]
        scores = torch.matmul(basket_att_emb, all_item_emb.T)
        
        return scores
    

if __name__ == "__main__":
    # Minimal sanity check
    import sys
    from pathlib import Path
    
    # Add parent directories to path
    sys.path.append(str(Path(__file__).parent.parent))
    
    try:
        from utils.config import Config, ModelConfig, DataConfig, TrainingConfig, EvaluationConfig, SystemConfig
        
        # Create test config with GRNN parameters
        test_config = Config(
            model=ModelConfig(
                variant="grnn",
                num_intent=5,
                grnn={
                    'rnn_hidden_dim': 32,
                    'rnn_num_layers': 1,
                    'sequence_max_length': 5,
                    'rnn_type': 'LSTM'
                }
            ),
            data=DataConfig(data_path="test", datagroup="test", dataset="test"),
            training=TrainingConfig(),
            evaluation=EvaluationConfig(),
            system=SystemConfig()
        )
        
        # Create test data config
        test_data_config = {
            'n_users': 100,
            'n_baskets': 200,
            'n_items': 1000,
            'adj_matrices': {}
        }
        
        # Create model
        model = GRNNModel(test_config, test_data_config)
        
        # Test forward pass
        batch = {
            'user_id': torch.randint(0, 100, (16,)),
            'basket_id': torch.randint(0, 200, (16,)),
            'item_id': torch.randint(0, 1000, (16,))
        }
        
        output = model(batch)
        
        print("✓ GRNNModel created and tested successfully")
        print(f"  Output keys: {list(output.keys())}")
        print(f"  Predictions shape: {output['predictions'].shape}")
        
    except Exception as e:
        print(f"✗ GRNNModel test failed: {e}")
        print("Note: Full testing requires proper imports and data") 