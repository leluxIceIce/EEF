"""
Advanced gradient pattern generators for artistic spectral image encoding.
Maps ecological relationships to visual patterns (wave, spiral, fractal, noise).
"""

import numpy as np
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class GradientPatternGenerator:
    """Generate deterministic gradient patterns parameterized by spectral features."""
    
    @staticmethod
    def apply_wave_gradient(
        img: np.ndarray,
        spectral_features: Dict[str, float],
        grid_size: int = 32,
    ) -> np.ndarray:
        """
        Apply wave pattern gradient.
        Wave frequency & amplitude determined by CHL vs ADG relationship.
        
        Args:
            img: (grid_size, grid_size, 3) RGB image
            spectral_features: Dict with at least 'CHL_OC4ME' and 'ADG443_NN'
            grid_size: Image dimensions
            
        Returns:
            Modified image with wave pattern overlay
        """
        img = img.astype(np.float32)
        
        chl = spectral_features.get('CHL_OC4ME', 0.5)
        adg = spectral_features.get('ADG443_NN', 0.5)
        
        # Determine wave parameters from feature ratio
        wave_ratio = (chl + 0.01) / (adg + 0.01)  # Avoid division by zero
        wave_ratio = np.clip(wave_ratio, 0.1, 10.0)
        
        frequency = 2.0 + wave_ratio * 3.0  # Range [2, 32] cycles
        amplitude = 0.2 + (wave_ratio - 0.1) / 9.9 * 0.1  # Range [0.2, 0.3]
        
        # Apply horizontal wave to each channel
        for x in range(grid_size):
            wave_value = amplitude * np.sin(2 * np.pi * frequency * x / grid_size)
            img[x, :, 0] = np.clip(img[x, :, 0] * (1.0 + wave_value * 0.3), 0, 255)
            img[x, :, 1] = np.clip(img[x, :, 1] * (1.0 + wave_value * 0.2), 0, 255)
            img[x, :, 2] = np.clip(img[x, :, 2] * (1.0 - wave_value * 0.15), 0, 255)
        
        return img
    
    @staticmethod
    def apply_spiral_gradient(
        img: np.ndarray,
        spectral_features: Dict[str, float],
        grid_size: int = 32,
    ) -> np.ndarray:
        """
        Apply spiral pattern gradient.
        Spiral tightness determined by TSM/CHL relationship.
        
        Args:
            img: (grid_size, grid_size, 3) RGB image
            spectral_features: Dict with at least 'TSM_NN' and 'CHL_OC4ME'
            grid_size: Image dimensions
            
        Returns:
            Modified image with spiral pattern overlay
        """
        img = img.astype(np.float32)
        center = grid_size / 2.0
        
        tsm = spectral_features.get('TSM_NN', 0.5)
        chl = spectral_features.get('CHL_OC4ME', 0.5)
        
        # Spiral tightness from TSM/CHL ratio
        spiral_ratio = (tsm + 0.01) / (chl + 0.01)
        spiral_ratio = np.clip(spiral_ratio, 0.1, 10.0)
        
        density = 1.0 + spiral_ratio * 2.0  # Range [1, 21] rotations
        
        # Create spiral pattern
        for y in range(grid_size):
            for x in range(grid_size):
                # Distance from center
                dx = x - center
                dy = y - center
                r = np.sqrt(dx**2 + dy**2)
                theta = np.arctan2(dy, dx)
                
                # Spiral function: brightness depends on spiral phase
                spiral_phase = theta + density * r / center
                spiral_value = 0.5 + 0.3 * np.sin(spiral_phase)
                
                # Apply spiral modulation
                img[y, x, 0] = np.clip(img[y, x, 0] * spiral_value, 0, 255)
                img[y, x, 1] = np.clip(img[y, x, 1] * spiral_value, 0, 255)
                img[y, x, 2] = np.clip(img[y, x, 2] * (1.0 - spiral_value * 0.2), 0, 255)
        
        return img
    
    @staticmethod
    def apply_fractal_gradient(
        img: np.ndarray,
        spectral_features: Dict[str, float],
        grid_size: int = 32,
    ) -> np.ndarray:
        """
        Apply Mandelbrot-inspired fractal pattern gradient.
        Fractal parameters determined by feature interactions (CHL * ADG * TSM).
        
        Args:
            img: (grid_size, grid_size, 3) RGB image
            spectral_features: Dict with ecological features
            grid_size: Image dimensions
            
        Returns:
            Modified image with fractal pattern overlay
        """
        img = img.astype(np.float32)
        
        chl = spectral_features.get('CHL_OC4ME', 0.5)
        adg = spectral_features.get('ADG443_NN', 0.5)
        tsm = spectral_features.get('TSM_NN', 0.5)
        
        # Fractal parameters from feature product
        interaction = chl * adg * tsm
        interaction = np.clip(interaction, 0.01, 1.0)
        
        # Julia set parameters
        c_real = -0.7 - interaction * 0.2
        c_imag = 0.27 + interaction * 0.1
        max_iter = int(10 + interaction * 50)  # Range [10, 60]
        
        # Compute Julia set
        for y in range(grid_size):
            for x in range(grid_size):
                # Map pixel to complex plane
                zx = (x - grid_size / 2) / (grid_size / 4)
                zy = (y - grid_size / 2) / (grid_size / 4)
                
                # Julia iteration
                iterations = 0
                while zx**2 + zy**2 < 4.0 and iterations < max_iter:
                    temp = zx**2 - zy**2 + c_real
                    zy = 2 * zx * zy + c_imag
                    zx = temp
                    iterations += 1
                
                # Map iteration count to brightness
                fractal_value = iterations / max_iter
                
                # Apply fractal modulation
                img[y, x, 0] = np.clip(img[y, x, 0] * (1.0 + fractal_value * 0.3), 0, 255)
                img[y, x, 1] = np.clip(img[y, x, 1] * (1.0 + fractal_value * 0.2), 0, 255)
                img[y, x, 2] = np.clip(img[y, x, 2] * (1.0 - fractal_value * 0.25), 0, 255)
        
        return img
    
    @staticmethod
    def perlin_noise_2d(
        x: float, y: float, scale: float = 1.0
    ) -> float:
        """
        Simple Perlin-like noise (using sine-based approximation).
        Not true Perlin noise, but deterministic and smooth.
        """
        n = np.sin(x * scale) * np.sin(y * scale) + np.sin((x + y) * scale * 0.5)
        return (n + 3.0) / 6.0  # Normalize to [0, 1]
    
    @staticmethod
    def apply_perlin_gradient_variant_1(
        img: np.ndarray,
        spectral_features: Dict[str, float],
        grid_size: int = 32,
    ) -> np.ndarray:
        """
        Apply Perlin noise pattern (variant 1).
        Noise scale determined by aphy_443.
        
        Args:
            img: (grid_size, grid_size, 3) RGB image
            spectral_features: Dict with 'aphy_443'
            grid_size: Image dimensions
            
        Returns:
            Modified image with Perlin noise overlay
        """
        img = img.astype(np.float32)
        
        aphy = spectral_features.get('aphy_443', 0.5)
        
        # Noise scale from absorption feature
        noise_scale = 2.0 + aphy * 5.0  # Range [2, 7]
        
        # Apply Perlin noise
        for y in range(grid_size):
            for x in range(grid_size):
                noise = GradientPatternGenerator.perlin_noise_2d(
                    x / grid_size, y / grid_size, scale=noise_scale
                )
                
                # Modulate each channel
                img[y, x, 0] = np.clip(img[y, x, 0] * (0.7 + noise * 0.3), 0, 255)
                img[y, x, 1] = np.clip(img[y, x, 1] * (0.8 + noise * 0.2), 0, 255)
                img[y, x, 2] = np.clip(img[y, x, 2] * (0.9 + noise * 0.1), 0, 255)
        
        return img
    
    @staticmethod
    def apply_perlin_gradient_variant_2(
        img: np.ndarray,
        spectral_features: Dict[str, float],
        grid_size: int = 32,
    ) -> np.ndarray:
        """
        Apply Perlin noise pattern (variant 2).
        Noise octaves determined by PAR (light availability).
        
        Args:
            img: (grid_size, grid_size, 3) RGB image
            spectral_features: Dict with 'PAR'
            grid_size: Image dimensions
            
        Returns:
            Modified image with Perlin noise overlay
        """
        img = img.astype(np.float32)
        
        par = spectral_features.get('PAR', 0.5)
        
        # Multiple octaves of noise (fBm-like)
        octaves = int(2 + par * 4)  # Range [2, 6]
        noise_scale = 3.0
        
        # Apply multi-octave noise
        for y in range(grid_size):
            for x in range(grid_size):
                total_noise = 0.0
                amplitude = 1.0
                max_amplitude = 0.0
                
                for octave in range(octaves):
                    scale = noise_scale * (2 ** octave)
                    total_noise += amplitude * GradientPatternGenerator.perlin_noise_2d(
                        x / grid_size, y / grid_size, scale=scale
                    )
                    max_amplitude += amplitude
                    amplitude *= 0.5
                
                noise = total_noise / max_amplitude if max_amplitude > 0 else 0.5
                
                # Modulate each channel
                img[y, x, 0] = np.clip(img[y, x, 0] * (0.6 + noise * 0.4), 0, 255)
                img[y, x, 1] = np.clip(img[y, x, 1] * (0.7 + noise * 0.3), 0, 255)
                img[y, x, 2] = np.clip(img[y, x, 2] * (0.8 + noise * 0.2), 0, 255)
        
        return img
    
    @staticmethod
    def apply_gradient(
        img: np.ndarray,
        gradient_type: str,
        spectral_features: Dict[str, float],
        grid_size: int = 32,
    ) -> np.ndarray:
        """
        Apply a gradient pattern based on type.
        
        Args:
            img: (grid_size, grid_size, 3) RGB image
            gradient_type: One of 'wave', 'spiral', 'fractal', 'perlin_noise_1', 'perlin_noise_2', 'none'
            spectral_features: Dict mapping feature names to normalized values [0, 1]
            grid_size: Image dimensions
            
        Returns:
            Modified image with gradient applied
        """
        if gradient_type == 'wave':
            return GradientPatternGenerator.apply_wave_gradient(img, spectral_features, grid_size)
        elif gradient_type == 'spiral':
            return GradientPatternGenerator.apply_spiral_gradient(img, spectral_features, grid_size)
        elif gradient_type == 'fractal':
            return GradientPatternGenerator.apply_fractal_gradient(img, spectral_features, grid_size)
        elif gradient_type == 'perlin_noise_1':
            return GradientPatternGenerator.apply_perlin_gradient_variant_1(img, spectral_features, grid_size)
        elif gradient_type == 'perlin_noise_2':
            return GradientPatternGenerator.apply_perlin_gradient_variant_2(img, spectral_features, grid_size)
        else:
            # No gradient (original behavior)
            return img


if __name__ == '__main__':
    # Test gradient generation
    logging.basicConfig(level=logging.INFO)
    
    test_img = np.ones((32, 32, 3), dtype=np.float32) * 100
    test_features = {
        'CHL_OC4ME': 0.6,
        'ADG443_NN': 0.4,
        'TSM_NN': 0.5,
        'aphy_443': 0.3,
        'PAR': 0.7,
    }
    
    gradient_types = ['wave', 'spiral', 'fractal', 'perlin_noise_1', 'perlin_noise_2']
    
    for grad_type in gradient_types:
        result = GradientPatternGenerator.apply_gradient(
            test_img.copy(), grad_type, test_features, grid_size=32
        )
        print(f"{grad_type}: min={result.min():.1f}, max={result.max():.1f}, mean={result.mean():.1f}")
