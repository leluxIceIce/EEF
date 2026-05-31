"""
Convert spectral data (8D) to synthetic 2D RGB images for cGAN training.
Each sample becomes multiple artistic variants using AutoML-optimized features + gradient patterns.

AutoML workflow:
1. Search optimal feature combinations & preprocessing strategies
2. Assign unique gradient types to top-5 AutoML pipelines
3. Generate 5 image variants per sample (one per pipeline/gradient combination)
4. Create dataset-specific "artistic signatures" for later cGAN training

All images encode the full ecological relationship set (CHL, aphy, ADG, TSM).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import logging
from typing import List, Dict, Tuple, Optional

from automl_config import AutoMLSearch, AutoMLPipeline, run_automl_search
from gradient_patterns import GradientPatternGenerator

logger = logging.getLogger(__name__)


def normalize_to_0_1(data: np.ndarray) -> np.ndarray:
    """Normalize data to [0, 1] range."""
    data_min = np.nanmin(data)
    data_max = np.nanmax(data)
    if data_max == data_min:
        return np.zeros_like(data)
    return (data - data_min) / (data_max - data_min)


def extract_features_for_pipeline(
    df: pd.DataFrame,
    pipeline: AutoMLPipeline,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Extract and preprocess features according to an AutoML pipeline.
    
    Args:
        df: Full dataframe
        pipeline: AutoMLPipeline specifying which features/preprocessing to use
        
    Returns:
        (preprocessed_features, feature_dict)
            preprocessed_features: (n_samples, n_features) array
            feature_dict: Dict mapping feature names to (n_samples,) normalized arrays
    """
    # Extract selected features, converting to numeric and handling errors
    feature_data = {}
    for feat_name in pipeline.feature_combination:
        feat_col = pd.to_numeric(df[feat_name], errors='coerce').fillna(0)
        feature_data[feat_name] = feat_col.values
    
    features = np.column_stack([feature_data[f] for f in pipeline.feature_combination]).astype(np.float32)
    
    # Apply preprocessing
    if pipeline.preprocessor_name != 'none':
        from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
        
        if pipeline.preprocessor_name == 'standard':
            preprocessor = StandardScaler()
        elif pipeline.preprocessor_name == 'robust':
            preprocessor = RobustScaler()
        elif pipeline.preprocessor_name == 'minmax':
            preprocessor = MinMaxScaler()
        else:
            preprocessor = None
        
        if preprocessor is not None:
            features = preprocessor.fit_transform(features)
    
    # Normalize each feature to [0, 1]
    feature_dict = {}
    for feat_name, feat_col_idx in zip(pipeline.feature_combination, range(len(pipeline.feature_combination))):
        feat_array = features[:, feat_col_idx]
        feature_dict[feat_name] = normalize_to_0_1(feat_array)
    
    return features, feature_dict


def create_spectral_image_from_pipeline(
    df: pd.DataFrame,
    sample_idx: int,
    pipeline: AutoMLPipeline,
    grid_size: int = 32,
) -> np.ndarray:
    """
    Create a single synthetic RGB image for one sample using an AutoML pipeline.
    
    Args:
        df: Dataframe with spectral data
        sample_idx: Index of sample to convert
        pipeline: AutoMLPipeline specifying features/preprocessing/gradient
        grid_size: Image size (NxN)
        
    Returns:
        (grid_size, grid_size, 3) uint8 RGB image
    """
    
    # Extract and preprocess features
    _, feature_dict = extract_features_for_pipeline(df, pipeline)
    
    # Define semantic RGB channel mapping (always same, regardless of pipeline)
    chl_features = [f for f in ['CHL_NN', 'CHL_OC4ME'] if f in pipeline.feature_combination]
    abs_features = [f for f in ['ADG443_NN', 'aphy_443', 'KD490_M07'] if f in pipeline.feature_combination]
    back_features = [f for f in ['bbp_443', 'TSM_NN', 'PAR'] if f in pipeline.feature_combination]
    
    # Average features per channel
    red_norm = np.mean([feature_dict[f][sample_idx] for f in chl_features]) if chl_features else 0.5
    green_norm = np.mean([feature_dict[f][sample_idx] for f in abs_features]) if abs_features else 0.5
    blue_norm = np.mean([feature_dict[f][sample_idx] for f in back_features]) if back_features else 0.5
    
    # Create base image: uniform fill with semantic colors
    img = np.zeros((grid_size, grid_size, 3), dtype=np.float32)
    img[:, :, 0] = red_norm
    img[:, :, 1] = green_norm
    img[:, :, 2] = blue_norm
    
    # Add spatial texture (original gradient for baseline)
    for i in range(grid_size):
        for j in range(grid_size):
            norm_i = i / grid_size
            norm_j = j / grid_size
            
            interaction = (red_norm * green_norm) * 0.5
            img[i, j, 0] += interaction * norm_i * 0.3
            img[i, j, 1] += (green_norm * blue_norm) * norm_j * 0.3
            img[i, j, 2] += (red_norm * blue_norm) * (norm_i + norm_j) * 0.15
    
    # Apply AutoML-assigned gradient pattern
    spectral_for_gradient = {
        f: feature_dict[f][sample_idx] 
        for f in pipeline.feature_combination
    }
    
    img = GradientPatternGenerator.apply_gradient(
        img, pipeline.gradient_type, spectral_for_gradient, grid_size
    )
    
    # Clip and convert to uint8
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    
    return img


def create_spectral_image_grid(
    df: pd.DataFrame,
    response_col: str,
    grid_size: int = 32,
    feature_subset: list = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Legacy function: Convert spectral measurements to synthetic RGB images (no AutoML).
    
    Kept for backward compatibility.
    """
    
    if feature_subset is None:
        feature_subset = ['CHL_NN', 'ADG443_NN', 'aphy_443', 'bbp_443', 'KD490_M07', 'TSM_NN', 'PAR']
    
    # Filter to available columns
    feature_subset = [f for f in feature_subset if f in df.columns]
    
    n_samples = len(df)
    images = np.zeros((n_samples, grid_size, grid_size, 3), dtype=np.uint8)
    labels = df[response_col].values
    
    # Extract and normalize feature data
    features = df[feature_subset].apply(pd.to_numeric, errors='coerce').fillna(0)
    
    # Define channel assignments (RGB)
    chl_features = ['CHL_NN', 'CHL_OC4ME'] if 'CHL_OC4ME' in feature_subset else ['CHL_NN']
    abs_features = ['ADG443_NN', 'aphy_443', 'KD490_M07']
    back_features = ['bbp_443', 'TSM_NN', 'PAR']
    
    # Aggregate features per channel (average across assigned features)
    red_data = features[[f for f in chl_features if f in feature_subset]].mean(axis=1).values
    green_data = features[[f for f in abs_features if f in feature_subset]].mean(axis=1).values
    blue_data = features[[f for f in back_features if f in feature_subset]].mean(axis=1).values
    
    red_norm = normalize_to_0_1(red_data)
    green_norm = normalize_to_0_1(green_data)
    blue_norm = normalize_to_0_1(blue_data)
    
    # Create images: fill grid with normalized values + gradient
    for idx in range(n_samples):
        # Base color (uniform fill)
        img = np.zeros((grid_size, grid_size, 3), dtype=np.float32)
        img[:, :, 0] = red_norm[idx]
        img[:, :, 1] = green_norm[idx]
        img[:, :, 2] = blue_norm[idx]
        
        # Add spatial texture: gradients encode fine-grained relationships
        for i in range(grid_size):
            for j in range(grid_size):
                # Create gradient texture encoding feature interactions
                norm_i = i / grid_size
                norm_j = j / grid_size
                
                # Modulate color with position-dependent information
                interaction = (red_norm[idx] * green_norm[idx]) * 0.5
                img[i, j, 0] += interaction * norm_i * 0.3
                img[i, j, 1] += (green_norm[idx] * blue_norm[idx]) * norm_j * 0.3
                img[i, j, 2] += (red_norm[idx] * blue_norm[idx]) * (norm_i + norm_j) * 0.15
        
        # Clip and convert to uint8
        images[idx] = np.clip(img * 255, 0, 255).astype(np.uint8)
    
    return images, labels


def save_image_dataset_with_automl(
    csv_path: Path,
    output_dir: Path,
    grid_size: int = 32,
    automl_max_iterations: int = 100,
    automl_seed: int = 42,
    skip_automl: bool = False,
) -> Path:
    """
    Generate and save spectral images using AutoML-optimized pipelines.
    
    For each sample: generates 5 image variants (one per top AutoML pipeline + gradient type).
    
    Args:
        csv_path: Path to spectral data CSV
        output_dir: Where to save images and metadata
        grid_size: Image size (NxN)
        automl_max_iterations: Max AutoML search iterations
        automl_seed: Random seed for reproducibility
        skip_automl: If True, use predefined pipelines (for testing)
        
    Returns:
        Path to metadata CSV
    """
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    df = pd.read_csv(csv_path, sep=';')
    logger.info(f'Loaded {len(df)} samples from {csv_path}')
    logger.info(f'Columns: {df.columns.tolist()}')
    
    # Run AutoML search
    if skip_automl:
        logger.info("Skipping AutoML search (using default configuration)")
        # Create a minimal dummy pipeline for testing
        from automl_config import AutoMLPipeline, AutoMLSearchSpace
        top_5 = [
            AutoMLPipeline(
                feature_combination=['CHL_OC4ME', 'ADG443_NN', 'TSM_NN'],
                preprocessor_name='standard',
                reduction_method='pca',
                score=0.3,
                feature_importance={'CHL_OC4ME': 0.8, 'ADG443_NN': 0.7, 'TSM_NN': 0.6},
            ),
            AutoMLPipeline(
                feature_combination=['CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'TSM_NN'],
                preprocessor_name='robust',
                reduction_method='pca',
                score=0.35,
                feature_importance={'CHL_OC4ME': 0.75, 'aphy_443': 0.65, 'ADG443_NN': 0.7, 'TSM_NN': 0.65},
            ),
            AutoMLPipeline(
                feature_combination=['CHL_OC4ME', 'ADG443_NN', 'aphy_443', 'bbp_443', 'TSM_NN'],
                preprocessor_name='minmax',
                reduction_method='pca',
                score=0.4,
                feature_importance={'CHL_OC4ME': 0.7, 'ADG443_NN': 0.65, 'aphy_443': 0.6, 'bbp_443': 0.5, 'TSM_NN': 0.7},
            ),
            AutoMLPipeline(
                feature_combination=['CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'KD490_M07', 'bbp_443', 'TSM_NN', 'PAR'],
                preprocessor_name='standard',
                reduction_method='pca',
                score=0.45,
                feature_importance={'CHL_OC4ME': 0.7, 'aphy_443': 0.6, 'ADG443_NN': 0.65, 'KD490_M07': 0.55, 'bbp_443': 0.5, 'TSM_NN': 0.65, 'PAR': 0.4},
            ),
            AutoMLPipeline(
                feature_combination=['CHL_NN', 'CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'bbp_443', 'KD490_M07', 'TSM_NN', 'PAR'],
                preprocessor_name='robust',
                reduction_method='pca',
                score=0.5,
                feature_importance={'CHL_NN': 0.5, 'CHL_OC4ME': 0.75, 'aphy_443': 0.6, 'ADG443_NN': 0.65, 'bbp_443': 0.5, 'KD490_M07': 0.55, 'TSM_NN': 0.65, 'PAR': 0.45},
            ),
        ]
        
        # Assign gradient types
        gradient_types = ['wave', 'spiral', 'fractal', 'perlin_noise_1', 'perlin_noise_2']
        for pipeline, gradient_type in zip(top_5, gradient_types):
            pipeline.gradient_type = gradient_type
    else:
        logger.info(f"Starting AutoML search with {automl_max_iterations} iterations...")
        top_5, automl_results_path = run_automl_search(
            csv_path,
            target_columns=['CHL_OC4ME', 'aphy_443', 'ADG443_NN', 'TSM_NN'],
            max_iterations=automl_max_iterations,
            random_seed=automl_seed,
        )
        logger.info(f"AutoML results saved to {automl_results_path}")
    
    # Create image directories
    image_dir = output_dir / 'spectral_images'
    image_dir.mkdir(exist_ok=True)
    
    # Generate images
    logger.info(f'Generating {len(df) * len(top_5)} images ({len(df)} samples × 5 pipelines)...')
    
    metadata_records = []
    image_count = 0
    
    for sample_idx in range(len(df)):
        if sample_idx % 50 == 0:
            logger.info(f"  Processing sample {sample_idx}/{len(df)}")
        
        for pipeline_rank, pipeline in enumerate(top_5):
            # Create image using this pipeline
            img = create_spectral_image_from_pipeline(
                df, sample_idx, pipeline, grid_size
            )
            
            # Save image
            img_filename = f'sample_{sample_idx:04d}_rank{pipeline_rank+1}_{pipeline.gradient_type}.png'
            img_path = image_dir / img_filename
            
            img_pil = Image.fromarray(img)
            img_pil.save(img_path)
            
            # Record metadata
            metadata_records.append({
                'sample_id': sample_idx,
                'filename': img_filename,
                'pipeline_rank': pipeline_rank + 1,
                'gradient_type': pipeline.gradient_type,
                'n_features': len(pipeline.feature_combination),
                'features': ','.join(pipeline.feature_combination),
                'preprocessor': pipeline.preprocessor_name,
                'reduction_method': pipeline.reduction_method,
                'pipeline_score': pipeline.score,
            })
            
            image_count += 1
    
    logger.info(f'Generated {image_count} images')
    
    # Save metadata
    metadata_df = pd.DataFrame(metadata_records)
    metadata_path = output_dir / 'spectral_images_metadata.csv'
    metadata_df.to_csv(metadata_path, index=False)
    logger.info(f'Saved metadata to {metadata_path}')
    
    # Create visualizations
    logger.info('Creating visualizations...')
    _create_visualizations(df, top_5, output_dir, grid_size)
    
    return metadata_path


def _create_visualizations(
    df: pd.DataFrame,
    top_5: List[AutoMLPipeline],
    output_dir: Path,
    grid_size: int = 32,
    n_samples_to_plot: int = 5,
) -> None:
    """Create visualization grids showing artistic diversity."""
    
    # Plot: Show same sample with all 5 gradient types (different pipelines)
    sample_indices = np.random.choice(len(df), min(n_samples_to_plot, len(df)), replace=False)
    
    for sample_idx in sample_indices:
        fig, axes = plt.subplots(1, 5, figsize=(15, 3))
        
        for pipeline_rank, (pipeline, ax) in enumerate(zip(top_5, axes)):
            img = create_spectral_image_from_pipeline(df, sample_idx, pipeline, grid_size)
            ax.imshow(img)
            ax.set_title(f'{pipeline.gradient_type}\n(rank {pipeline_rank+1})')
            ax.axis('off')
        
        plt.suptitle(f'Sample {sample_idx}: 5 Gradient Types (Different AutoML Pipelines)')
        plt.tight_layout()
        
        vis_path = output_dir / f'visualization_sample_{sample_idx:04d}.png'
        plt.savefig(vis_path, dpi=100, bbox_inches='tight')
        plt.close()
        logger.info(f'Saved visualization to {vis_path}')
    
    # Plot: Show diversity across samples (same pipeline, different samples)
    for pipeline_rank, pipeline in enumerate(top_5):
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        
        for plot_idx, ax in enumerate(axes.flat):
            if plot_idx < len(sample_indices):
                sample_idx = sample_indices[plot_idx]
                img = create_spectral_image_from_pipeline(df, sample_idx, pipeline, grid_size)
                ax.imshow(img)
                ax.set_title(f'Sample {sample_idx}')
            ax.axis('off')
        
        plt.suptitle(f'Pipeline Rank {pipeline_rank+1} ({pipeline.gradient_type}): Across {len(sample_indices)} Samples')
        plt.tight_layout()
        
        vis_path = output_dir / f'visualization_pipeline_rank_{pipeline_rank+1}_{pipeline.gradient_type}.png'
        plt.savefig(vis_path, dpi=100, bbox_inches='tight')
        plt.close()
        logger.info(f'Saved visualization to {vis_path}')


def interactive_cli():
    """Interactive command-line interface for spectral image generation."""
    
    print("\n" + "="*70)
    print("🌊 AutoML-Guided Spectral-to-Image Generator")
    print("="*70)
    
    # Step 1: Ask for CSV path (required)
    print("\n📁 STEP 1: Select input data")
    print("-" * 70)
    
    csv_path = None
    while csv_path is None:
        path_input = input("Enter path to spectral CSV file: ").strip()
        
        if not path_input:
            print("❌ Path cannot be empty. Please try again.")
            continue
        
        csv_path = Path(path_input)
        
        if not csv_path.exists():
            print(f"❌ File not found: {csv_path}")
            csv_path = None
            continue
        
        if not csv_path.suffix.lower() == '.csv':
            print(f"❌ File is not a CSV: {csv_path.suffix}")
            csv_path = None
            continue
        
        # Check file size
        size_mb = csv_path.stat().st_size / (1024 * 1024)
        print(f"✅ Loaded: {csv_path.name} ({size_mb:.1f} MB)")
    
    # Step 2: Show defaults & ask if user wants to customize
    print("\n⚙️  STEP 2: Configuration")
    print("-" * 70)
    
    defaults = {
        'output_dir': csv_path.parent,
        'grid_size': 32,
        'automl_max_iterations': 100,
        'automl_seed': 42,
        'skip_automl': False,
    }
    
    print(f"Default output directory: {defaults['output_dir']}")
    print(f"Default grid size: {defaults['grid_size']}×{defaults['grid_size']}")
    print(f"Default AutoML iterations: {defaults['automl_max_iterations']}")
    print(f"Default random seed: {defaults['automl_seed']}")
    print(f"AutoML search: {'Disabled' if defaults['skip_automl'] else 'Enabled'}")
    
    customize_input = input("\nCustomize settings? (y/n, default=n): ").strip().lower()
    
    if customize_input == 'y':
        # Output directory
        out_input = input(f"Output directory (default: {defaults['output_dir']}): ").strip()
        if out_input:
            defaults['output_dir'] = Path(out_input)
            defaults['output_dir'].mkdir(parents=True, exist_ok=True)
        
        # Grid size
        grid_input = input(f"Image grid size (default: {defaults['grid_size']}): ").strip()
        if grid_input:
            try:
                defaults['grid_size'] = int(grid_input)
            except ValueError:
                print(f"Invalid grid size, using default: {defaults['grid_size']}")
        
        # AutoML iterations
        iter_input = input(f"AutoML max iterations (default: {defaults['automl_max_iterations']}): ").strip()
        if iter_input:
            try:
                defaults['automl_max_iterations'] = int(iter_input)
            except ValueError:
                print(f"Invalid iterations, using default: {defaults['automl_max_iterations']}")
        
        # Skip AutoML?
        skip_input = input("Skip AutoML search? (y/n, default=n): ").strip().lower()
        if skip_input == 'y':
            defaults['skip_automl'] = True
            print("⚠️  Using predefined pipelines (faster, but not optimized for your data)")
    
    # Step 3: Summary & confirmation
    print("\n📋 SUMMARY")
    print("-" * 70)
    print(f"Input:          {csv_path}")
    print(f"Output:         {defaults['output_dir']}")
    print(f"Grid size:      {defaults['grid_size']}×{defaults['grid_size']}")
    print(f"AutoML search:  {('❌ Disabled' if defaults['skip_automl'] else '✅ Enabled (' + str(defaults['automl_max_iterations']) + ' iterations)')}")
    
    confirm_input = input("\nProceed? (y/n): ").strip().lower()
    if confirm_input != 'y':
        print("\n❌ Cancelled by user.")
        return
    
    # Step 4: Run generation
    print("\n🚀 Starting image generation...")
    print("=" * 70)
    
    try:
        metadata_path = save_image_dataset_with_automl(
            csv_path=csv_path,
            output_dir=defaults['output_dir'],
            grid_size=defaults['grid_size'],
            automl_max_iterations=defaults['automl_max_iterations'],
            automl_seed=defaults['automl_seed'],
            skip_automl=defaults['skip_automl'],
        )
        
        print("\n" + "=" * 70)
        print("✅ SUCCESS! Image generation complete!")
        print("=" * 70)
        print(f"📁 Images:   {defaults['output_dir'] / 'spectral_images'}")
        print(f"📊 Metadata: {metadata_path}")
        print(f"\nYou can now use these images for cGAN training!")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print("\n" + "=" * 70)
        print(f"❌ ERROR: {str(e)}")
        print("=" * 70)
        logger.exception("Full error trace:")
        raise


def parse_args():
    """Parse command-line arguments (for non-interactive mode)."""
    import argparse
    parser = argparse.ArgumentParser(
        description='Convert spectral data to synthetic RGB images with AutoML-guided feature selection.'
    )
    parser.add_argument('csv_path', nargs='?', type=Path, help='Path to CSV dataset (optional, will prompt if not provided)')
    parser.add_argument('--output-dir', type=Path, help='Output directory (default: same as CSV)')
    parser.add_argument('--grid-size', type=int, default=32, help='Image size (NxN)')
    parser.add_argument('--automl-max-iterations', type=int, default=100, help='Max AutoML search iterations')
    parser.add_argument('--automl-seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--skip-automl', action='store_true', help='Skip AutoML search (use default pipelines)')
    parser.add_argument('--no-interactive', action='store_true', help='Run in non-interactive mode (requires all args)')
    return parser.parse_args()


if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    args = parse_args()
    
    # Check if running in interactive mode
    if args.csv_path is None and not args.no_interactive:
        # Interactive mode
        interactive_cli()
    else:
        # Non-interactive mode (legacy CLI)
        if args.csv_path is None:
            print("❌ Error: CSV path required in non-interactive mode (--no-interactive)")
            exit(1)
        
        output_dir = args.output_dir or args.csv_path.parent
        
        metadata_path = save_image_dataset_with_automl(
            csv_path=args.csv_path,
            output_dir=output_dir,
            grid_size=args.grid_size,
            automl_max_iterations=args.automl_max_iterations,
            automl_seed=args.automl_seed,
            skip_automl=args.skip_automl,
        )
        
        logger.info(f"\n✅ AutoML-guided image generation complete!")
        logger.info(f"📁 Images: {output_dir / 'spectral_images'}")
        logger.info(f"📊 Metadata: {metadata_path}")
