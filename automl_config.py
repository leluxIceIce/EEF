"""
AutoML configuration and pipeline management for spectral feature optimization.
Uses Naive AutoML to systematically explore feature combinations and preprocessing strategies
to identify optimal pipelines for encoding ecological relationships in synthetic images.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class AutoMLSearchSpace:
    """Define the AutoML search space for ecological feature optimization."""
    
    # Available preprocessors
    PREPROCESSORS = {
        'none': None,
        'standard': StandardScaler(),
        'robust': RobustScaler(),
        'minmax': MinMaxScaler(),
    }
    
    # Ecological feature groupings
    FEATURE_GROUPS = {
        'photosynthetic': ['CHL_NN', 'CHL_OC4ME'],  # Chlorophyll proxies
        'absorbing': ['ADG443_NN', 'aphy_443', 'KD490_M07'],  # Absorption properties
        'scattering': ['bbp_443', 'TSM_NN', 'PAR'],  # Particle/light properties
    }
    
    # Feature combination strategies (what subset of all 8 features to use)
    FEATURE_COMBINATIONS = [
        ['CHL_OC4ME', 'ADG443_NN', 'TSM_NN'],  # Core 3 ecological drivers
        ['CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'TSM_NN'],  # Core 4
        ['CHL_OC4ME', 'ADG443_NN', 'aphy_443', 'bbp_443', 'TSM_NN'],  # 5 features
        ['CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'KD490_M07', 'bbp_443', 'TSM_NN', 'PAR'],  # 7 features
        ['CHL_NN', 'CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'bbp_443', 'KD490_M07', 'TSM_NN', 'PAR'],  # All 8
    ]
    
    # Dimensionality reduction strategies (2D projection for image encoding)
    REDUCTION_METHODS = ['pca', 'feature_selection', 'weighted_mean']
    
    # Gradient pattern types (assigned to top pipelines)
    GRADIENT_TYPES = ['wave', 'spiral', 'fractal', 'perlin_noise_1', 'perlin_noise_2']


class PipelineEvaluator:
    """Evaluate pipeline quality based on ecological relationship encoding."""
    
    @staticmethod
    def compute_reconstruction_error(
        features: np.ndarray,
        targets: List[np.ndarray],
        method: str = 'pca',
    ) -> float:
        """
        Compute how well a feature set reconstructs ecological targets.
        Lower error = better encoding of ecological relationships.
        
        Args:
            features: (n_samples, n_features) array of preprocessed features
            targets: List of (n_samples,) arrays for CHL_OC4ME, aphy_443, ADG443_NN, TSM_NN
            method: 'pca' for PCA reconstruction, 'correlation' for correlation-based
            
        Returns:
            reconstruction_error: float in [0, 1] (lower is better)
        """
        if method == 'pca':
            pca = PCA(n_components=2)
            try:
                pca.fit(features)
                features_2d = pca.transform(features)
                features_reconstructed = pca.inverse_transform(features_2d)
                mse = np.mean((features - features_reconstructed) ** 2)
                # Normalize by feature variance
                feature_var = np.var(features)
                if feature_var > 0:
                    normalized_error = mse / feature_var
                else:
                    normalized_error = 1.0
                return min(normalized_error, 1.0)  # Cap at 1.0
            except Exception as e:
                logger.warning(f"PCA evaluation failed: {e}")
                return 1.0
        
        elif method == 'correlation':
            # Average correlation between features and all targets
            correlations = []
            for target in targets:
                # Avoid NaN values
                valid_idx = ~(np.isnan(features).any(axis=1) | np.isnan(target))
                if valid_idx.sum() > 2:
                    for feat_col in range(features.shape[1]):
                        try:
                            corr = np.abs(np.corrcoef(features[valid_idx, feat_col], target[valid_idx])[0, 1])
                            if not np.isnan(corr):
                                correlations.append(corr)
                        except Exception:
                            pass
            
            if correlations:
                avg_corr = np.mean(correlations)
                return 1.0 - avg_corr  # Higher correlation = lower error
            else:
                return 1.0
        
        else:
            raise ValueError(f"Unknown evaluation method: {method}")


class AutoMLPipeline:
    """Represents a single AutoML pipeline candidate."""
    
    def __init__(
        self,
        feature_combination: List[str],
        preprocessor_name: str,
        reduction_method: str,
        score: float,
        feature_importance: Optional[Dict[str, float]] = None,
    ):
        self.feature_combination = feature_combination
        self.preprocessor_name = preprocessor_name
        self.reduction_method = reduction_method
        self.score = score
        self.feature_importance = feature_importance or {}
        self.gradient_type = None  # Will be assigned based on rank
        
    def __repr__(self):
        return (
            f"AutoMLPipeline("
            f"features={len(self.feature_combination)}, "
            f"preprocessor={self.preprocessor_name}, "
            f"reduction={self.reduction_method}, "
            f"score={self.score:.4f})"
        )


class AutoMLSearch:
    """Systematic AutoML search over feature combinations and preprocessing strategies."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        target_columns: List[str],  # Ecological targets: CHL_OC4ME, aphy_443, ADG443_NN, TSM_NN
        max_iterations: int = 100,
        early_stopping_rounds: int = 20,
        random_seed: int = 42,
    ):
        self.df = df
        self.target_columns = [col for col in target_columns if col in df.columns]
        self.max_iterations = max_iterations
        self.early_stopping_rounds = early_stopping_rounds
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)
        
        self.search_space = AutoMLSearchSpace()
        self.pipelines: List[AutoMLPipeline] = []
        self.best_score = float('inf')
        self.no_improvement_count = 0
        
        logger.info(f"AutoML Search initialized with {self.max_iterations} iterations")
        logger.info(f"Target columns: {self.target_columns}")
    
    def run_search(self) -> List[AutoMLPipeline]:
        """Execute AutoML search over feature combinations and preprocessing."""
        
        logger.info("Starting AutoML search...")
        
        # Extract targets
        targets = []
        for col in self.target_columns:
            target_col = pd.to_numeric(self.df[col], errors='coerce').fillna(0).values
            targets.append(target_col)
        
        iteration = 0
        feature_combos = self.search_space.FEATURE_COMBINATIONS
        preprocessors = list(self.search_space.PREPROCESSORS.keys())
        reduction_methods = self.search_space.REDUCTION_METHODS
        
        # Greedy search: iterate through combinations
        for combo_idx in range(len(feature_combos)):
            for prep_idx in range(len(preprocessors)):
                for red_idx in range(len(reduction_methods)):
                    iteration += 1
                    
                    if iteration > self.max_iterations:
                        logger.info(f"Reached max iterations ({self.max_iterations})")
                        break
                    
                    # Get current combination
                    feature_combo = feature_combos[combo_idx]
                    preprocessor_name = preprocessors[prep_idx]
                    reduction_method = reduction_methods[red_idx]
                    
                    # Filter available features
                    available_features = [f for f in feature_combo if f in self.df.columns]
                    
                    if not available_features:
                        continue
                    
                    # Extract and preprocess features
                    feature_data = {}
                    for feat_name in available_features:
                        feat_col = pd.to_numeric(self.df[feat_name], errors='coerce').fillna(0)
                        feature_data[feat_name] = feat_col.values
                    
                    features = np.column_stack([feature_data[f] for f in available_features]).astype(np.float32)
                    
                    preprocessor = self.search_space.PREPROCESSORS[preprocessor_name]
                    if preprocessor is not None:
                        try:
                            features = preprocessor.fit_transform(features)
                        except Exception as e:
                            logger.warning(f"Preprocessing failed: {e}")
                            continue
                    
                    # Evaluate pipeline
                    score = PipelineEvaluator.compute_reconstruction_error(
                        features, targets, method='pca'
                    )
                    
                    # Compute feature importance (correlation with targets)
                    feature_importance = {}
                    for feat_name in available_features:
                        feat_col = pd.to_numeric(self.df[feat_name], errors='coerce').fillna(0).values
                        corrs = []
                        for target in targets:
                            try:
                                corr = np.abs(np.corrcoef(feat_col, target)[0, 1])
                                if not np.isnan(corr):
                                    corrs.append(corr)
                            except Exception:
                                pass
                        feature_importance[feat_name] = np.mean(corrs) if corrs else 0.0
                    
                    # Create pipeline
                    pipeline = AutoMLPipeline(
                        feature_combination=available_features,
                        preprocessor_name=preprocessor_name,
                        reduction_method=reduction_method,
                        score=score,
                        feature_importance=feature_importance,
                    )
                    
                    self.pipelines.append(pipeline)
                    
                    # Early stopping check
                    if score < self.best_score:
                        self.best_score = score
                        self.no_improvement_count = 0
                        logger.info(
                            f"Iter {iteration}: New best score = {score:.4f} | "
                            f"{len(available_features)} features | "
                            f"preprocessor={preprocessor_name} | "
                            f"reduction={reduction_method}"
                        )
                    else:
                        self.no_improvement_count += 1
                        if self.no_improvement_count >= self.early_stopping_rounds:
                            logger.info(f"Early stopping: {self.early_stopping_rounds} iterations without improvement")
                            break
                
                if self.no_improvement_count >= self.early_stopping_rounds:
                    break
            
            if iteration > self.max_iterations:
                break
        
        # Sort by score and return top-5
        self.pipelines.sort(key=lambda p: p.score)
        top_5 = self.pipelines[:5]
        
        # Assign gradient types to top pipelines
        for rank, pipeline in enumerate(top_5):
            pipeline.gradient_type = self.search_space.GRADIENT_TYPES[rank]
        
        logger.info(f"\nTop-5 AutoML Pipelines (ranked by reconstruction error):")
        for rank, pipeline in enumerate(top_5):
            logger.info(f"\nRank {rank+1}: {pipeline}")
            logger.info(f"  Features: {pipeline.feature_combination}")
            logger.info(f"  Feature importance: {pipeline.feature_importance}")
            logger.info(f"  Gradient type: {pipeline.gradient_type}")
        
        return top_5
    
    def save_results(self, output_path: Path) -> None:
        """Save AutoML search results to CSV."""
        
        results = []
        for rank, pipeline in enumerate(self.pipelines[:10]):  # Save top-10
            results.append({
                'rank': rank + 1,
                'score': pipeline.score,
                'n_features': len(pipeline.feature_combination),
                'features': ','.join(pipeline.feature_combination),
                'preprocessor': pipeline.preprocessor_name,
                'reduction_method': pipeline.reduction_method,
                'gradient_type': pipeline.gradient_type or 'none',
                'feature_importance': str(pipeline.feature_importance),
            })
        
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_path, index=False)
        logger.info(f"Saved AutoML results to {output_path}")


def run_automl_search(
    csv_path: Path,
    target_columns: List[str] = None,
    max_iterations: int = 100,
    random_seed: int = 42,
) -> Tuple[List[AutoMLPipeline], Path]:
    """
    High-level function to run AutoML search and save results.
    
    Args:
        csv_path: Path to spectral data CSV
        target_columns: Ecological target columns (default: all 4 ecological outputs)
        max_iterations: Maximum search iterations
        random_seed: Random seed for reproducibility
        
    Returns:
        (top_5_pipelines, results_csv_path)
    """
    
    if target_columns is None:
        target_columns = ['CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'TSM_NN']
    
    df = pd.read_csv(csv_path, sep=';')
    logger.info(f"Loaded {len(df)} samples, columns: {df.columns.tolist()}")
    
    # Run search
    search = AutoMLSearch(
        df,
        target_columns=target_columns,
        max_iterations=max_iterations,
        early_stopping_rounds=20,
        random_seed=random_seed,
    )
    
    top_5 = search.run_search()
    
    # Save results
    output_dir = csv_path.parent
    results_path = output_dir / 'automl_results.csv'
    search.save_results(results_path)
    
    return top_5, results_path


if __name__ == '__main__':
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if len(sys.argv) < 2:
        print("Usage: python automl_config.py <csv_path> [--max-iterations N]")
        sys.exit(1)
    
    csv_path = Path(sys.argv[1])
    max_iterations = 100
    
    if '--max-iterations' in sys.argv:
        max_iterations = int(sys.argv[sys.argv.index('--max-iterations') + 1])
    
    top_5, results_path = run_automl_search(csv_path, max_iterations=max_iterations)
