"""
Multi-agent optimization for ecosystem design.
Agents (plants) self-organize, respecting constraints and forming symbiosis networks.

Key concept: Use RL + physics-based penalties to evolve a beautiful, stable ecosystem.
"""

import numpy as np
import pandas as pd
import json
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt


@dataclass
class Plant:
    """Represents a plant in the ecosystem."""
    x: float  # Position
    y: float
    plant_type: str  # e.g., 'nitrogen_fixer', 'deep_root', 'nurse_plant'
    root_depth: float
    canopy_radius: float
    height: float
    nutrient_needs: dict  # {'N': 0.5, 'P': 0.3, 'K': 0.4}
    symbionts: List[str] = None  # e.g., ['mycorrhizal_fungi', 'nitrogen_bacteria']
    fitness: float = 0.0
    
    def __post_init__(self):
        if self.symbionts is None:
            self.symbionts = []


@dataclass
class Soil:
    """Soil state at a location."""
    x: float
    y: float
    nutrients: dict  # {'N': amount, 'P': amount, 'K': amount}
    contaminants: dict  # {'Pb': amount, 'Cd': amount}
    microbial_diversity: float  # 0-1


class EcosystemSimulator:
    """Simulate plant growth and nutrient dynamics with multi-agent optimization."""
    
    def __init__(self, width: float = 100, height: float = 100):
        self.width = width
        self.height = height
        self.plants: List[Plant] = []
        self.soil_map = {}  # {(x, y): Soil}
        self.time_step = 0
        self.history = []
        self.snapshots: List[Dict[str, Any]] = []  # Store state at each timestep
        
        # Phytoremediation plant database
        self.plant_database = {
            'hyperaccumulator': {
                'root_depth': 2.0,
                'canopy_radius': 1.5,
                'height': 3.0,
                'nutrient_needs': {'N': 0.3, 'P': 0.2, 'K': 0.2},
                'contaminant_uptake': {'Pb': 0.8, 'Cd': 0.6},
                'symbionts': ['mycorrhizal_fungi'],
                'color': '#FF4444',
            },
            'nitrogen_fixer': {
                'root_depth': 3.0,
                'canopy_radius': 2.0,
                'height': 4.0,
                'nutrient_needs': {'N': 0.1, 'P': 0.4, 'K': 0.3},
                'symbionts': ['nitrogen_bacteria', 'mycorrhizal_fungi'],
                'color': '#44FF44',
            },
            'nurse_plant': {
                'root_depth': 1.5,
                'canopy_radius': 3.0,
                'height': 5.0,
                'nutrient_needs': {'N': 0.6, 'P': 0.3, 'K': 0.4},
                'symbionts': ['mycorrhizal_fungi'],
                'color': '#4444FF',
            },
            'pioneer': {
                'root_depth': 1.0,
                'canopy_radius': 1.0,
                'height': 2.0,
                'nutrient_needs': {'N': 0.2, 'P': 0.1, 'K': 0.1},
                'symbionts': ['nitrogen_bacteria'],
                'color': '#FFFF44',
            },
        }
    
    def add_plant(self, x: float, y: float, plant_type: str) -> None:
        """Add a plant to the ecosystem."""
        if plant_type not in self.plant_database:
            raise ValueError(f'Unknown plant type: {plant_type}')
        
        spec = self.plant_database[plant_type]
        plant = Plant(
            x=x, y=y, plant_type=plant_type,
            root_depth=spec['root_depth'],
            canopy_radius=spec['canopy_radius'],
            height=spec['height'],
            nutrient_needs=spec['nutrient_needs'],
            symbionts=spec['symbionts'],
        )
        self.plants.append(plant)
    
    def distance(self, p1: Plant, p2: Plant) -> float:
        """Euclidean distance between two plants."""
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

    def distance_xy(self, x: float, y: float, other: Plant) -> float:
        """Distance from an (x,y) coordinate to a plant."""
        return np.sqrt((x - other.x)**2 + (y - other.y)**2)

    def get_neighbors(self, x: float, y: float, radius: float = 12.0, exclude: Plant = None) -> List[Plant]:
        return [p for p in self.plants if p is not exclude and self.distance_xy(x, y, p) < radius]

    def symbiosis_score(self, plant_type: str, x: float, y: float, radius: float = 12.0, exclude: Plant = None) -> float:
        """Score placement based on symbiosis alignment and ecosystem balance."""
        candidate = self.plant_database[plant_type]
        candidate_symbionts = set(candidate['symbionts'])
        neighbors = self.get_neighbors(x, y, radius, exclude=exclude)

        if not neighbors:
            return 0.5  # Isolated placement gets base score

        score = 0.0
        neighbor_types = {}
        symbiosis_matches = 0
        
        for neighbor in neighbors:
            neighbor_types[neighbor.plant_type] = neighbor_types.get(neighbor.plant_type, 0) + 1
            
            # Heavy reward for symbiosis matches
            if candidate_symbionts & set(neighbor.symbionts):
                symbiosis_matches += 1
                score += 0.8
            
            # Penalize same-type clustering
            if neighbor.plant_type == plant_type:
                score -= 0.4
            
            # Reward neighbor diversity
            if neighbor.plant_type != plant_type:
                score += 0.3
            
            # Penalize canopy overlap (spatial conflict)
            dist = self.distance_xy(x, y, neighbor)
            min_distance = max(1.0, neighbor.canopy_radius + candidate['canopy_radius'])
            if dist < min_distance:
                score -= 0.5

        # Bonus for diversity of neighbors
        score += len(neighbor_types) * 0.2
        
        # Bonus for symbiosis matches
        score += symbiosis_matches * 0.4
        
        # Penalty for extreme crowding
        if len(neighbors) > 10:
            score -= (len(neighbors) - 10) * 0.1
        
        return max(-1.0, score)

    def can_place_at(self, x: float, y: float, min_distance: float = 2.0) -> bool:
        if x < 0 or y < 0 or x > self.width or y > self.height:
            return False
        for plant in self.plants:
            if self.distance_xy(x, y, plant) < min_distance:
                return False
        return True

    def propose_growth_candidate(self) -> Optional[Tuple[float, str, float, float]]:
        if not self.plants:
            return 0.0, list(self.plant_database.keys())[0], self.width / 2, self.height / 2

        anchor = np.random.choice(self.plants)
        angle = np.random.uniform(0, 2 * np.pi)
        radius = np.random.uniform(3.0, 12.0)
        x = np.clip(anchor.x + np.cos(angle) * radius, 0, self.width)
        y = np.clip(anchor.y + np.sin(angle) * radius, 0, self.height)

        if not self.can_place_at(x, y):
            return None

        best_score = -np.inf
        best_type = None
        for plant_type in self.plant_database:
            score = self.symbiosis_score(plant_type, x, y)
            if score > best_score:
                best_score = score
                best_type = plant_type

        return best_score, best_type, x, y

    def grow_generation(self, max_new: int = 4) -> int:
        """Intelligently grow generation with fitness-aware multi-objective optimization."""
        # Calculate current fitness before adding plants
        current_avg_fitness = np.mean([p.fitness for p in self.plants]) if self.plants else 0.0
        
        # Propose candidates and evaluate them
        candidates = []
        for _ in range(max_new * 5):  # Try more candidates
            proposal = self.propose_growth_candidate()
            if proposal is None:
                continue
            
            score, plant_type, x, y = proposal
            if plant_type is None:
                continue
            
            # Only consider high-quality placements
            if score < 0.1:
                continue
            
            candidates.append((score, plant_type, x, y))
        
        # Sort by symbiosis score (descending)
        candidates.sort(reverse=True, key=lambda c: c[0])
        
        # Add plants only if they maintain or improve overall fitness
        added = 0
        for score, plant_type, x, y in candidates[:max_new]:
            # Create temporary plant to test fitness impact
            self.add_plant(x, y, plant_type)
            
            # Recalculate fitness with new plant
            for plant in self.plants:
                self.calculate_fitness(plant)
            
            new_avg_fitness = np.mean([p.fitness for p in self.plants])
            
            # Accept plant only if it doesn't significantly degrade fitness
            # Allow small drops (5%) but reject if large drops occur
            fitness_ratio = new_avg_fitness / max(current_avg_fitness, 0.01)
            
            if fitness_ratio >= 0.95 or (added < 1 and fitness_ratio >= 0.90):
                # Accept: maintains fitness or first plant with minor drop
                added += 1
                current_avg_fitness = new_avg_fitness
            else:
                # Reject: too much fitness loss
                self.plants.pop()
        
        return added

    def species_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for plant in self.plants:
            counts[plant.plant_type] = counts.get(plant.plant_type, 0) + 1
        return counts

    def overall_symbiosis_score(self) -> float:
        if not self.plants:
            return 0.0
        scores = [self.symbiosis_score(plant.plant_type, plant.x, plant.y, exclude=plant) for plant in self.plants]
        return float(np.mean(scores))

    def overall_diversity(self) -> float:
        counts = self.species_counts()
        total = len(self.plants)
        if total == 0:
            return 0.0
        proportions = [count / total for count in counts.values()]
        return float(1.0 - sum(p ** 2 for p in proportions))

    def calculate_fitness(self, plant: Plant) -> float:
        """
        Calculate plant fitness based on multi-objective optimization:
        1. Symbiosis partnerships (primary driver)
        2. Neighbor diversity (secondary driver)
        3. Mild competition penalty (not aggressive)
        4. Position quality
        """
        fitness = 0.5  # Base fitness (conservative)
        
        # Strong symbiosis bonus: each compatible neighbor is valuable
        neighbors = self.get_neighbors(plant.x, plant.y, radius=12.0)
        neighbor_types = {}
        symbiosis_count = 0
        
        for neighbor in neighbors:
            neighbor_types[neighbor.plant_type] = neighbor_types.get(neighbor.plant_type, 0) + 1
            # Check if symbionts align
            if set(plant.symbionts) & set(neighbor.symbionts):
                symbiosis_count += 1
        
        # Primary fitness driver: symbiosis partnerships (+0.3 per compatible neighbor, max +0.9)
        symbiosis_bonus = min(0.9, symbiosis_count * 0.3)
        fitness += symbiosis_bonus
        
        # Secondary driver: diversity of neighbors (+0.2 max for having different types nearby)
        diversity_bonus = min(0.2, len(neighbor_types) * 0.1)
        fitness += diversity_bonus
        
        # Mild competition penalty: only penalize extreme crowding (-0.1 max)
        # Don't penalize normal density
        if len(neighbors) > 8:
            crowding_penalty = min(0.1, (len(neighbors) - 8) * 0.02)
            fitness -= crowding_penalty
        
        # Small penalty for same-type clustering (prevents monoculture)
        same_type_neighbors = neighbor_types.get(plant.plant_type, 0)
        if same_type_neighbors > 3:
            monoculture_penalty = (same_type_neighbors - 3) * 0.05
            fitness -= monoculture_penalty
        
        plant.fitness = max(0.0, min(2.0, fitness))  # Clamp between 0 and 2
        return plant.fitness
    
    def simulate_step(self) -> None:
        """Simulate one time step of ecosystem dynamics."""

        # Conservative growth rate: decreases as population increases
        # Start with 2-3 plants, level off at 1 plant per generation for large populations
        growth_rate = max(1, int(3 - len(self.plants) * 0.02))
        self.grow_generation(max_new=growth_rate)

        # Recalculate fitness after changes
        for plant in self.plants:
            self.calculate_fitness(plant)

        # Selective mortality: remove very low fitness plants
        # Only apply mild culling (5% threshold)
        removal_threshold = 0.3
        survivors = []
        for plant in self.plants:
            # Keep high-fitness plants, cull very low fitness with probability
            if plant.fitness > removal_threshold or np.random.random() < (plant.fitness / removal_threshold):
                survivors.append(plant)
        self.plants = survivors

        # Nutrient diffusion and uptake
        for plant in self.plants:
            # Simple: nutrients diffuse outward, plants absorb nearby
            # Real: would use PDE solvers
            pass

        # Capture snapshot after growth and pruning
        self.capture_snapshot()

        self.time_step += 1
        self.history.append(len(self.plants))
    
    def capture_snapshot(self) -> None:
        """Save current ecosystem state as a snapshot with reduced precision."""
        counts = self.species_counts()
        snapshot = {
            'time_step': self.time_step,
            'population': len(self.plants),
            'fill_ratio': round(min(1.0, len(self.plants) / 100.0), 2),
            'symbiosis_score': round(self.overall_symbiosis_score(), 2),
            'diversity': round(self.overall_diversity(), 2),
            'species_counts': counts,
            'plants': [
                {
                    'x': round(p.x, 1),
                    'y': round(p.y, 1),
                    'plant_type': p.plant_type,
                    'height': round(p.height, 1),
                    'canopy_radius': round(p.canopy_radius, 1),
                    'fitness': round(p.fitness, 2),
                    'color': self.plant_database[p.plant_type]['color'],
                }
                for p in self.plants
            ],
            'width': self.width,
            'height': self.height,
        }
        self.snapshots.append(snapshot)
    
    def save_snapshots(self, output_path: str) -> None:
        """Save all snapshots to JSON for Three.js visualization."""
        with open(output_path, 'w') as f:
            json.dump(self.snapshots, f, indent=2)
        print(f'Saved {len(self.snapshots)} snapshots to {output_path}')
    
    def random_initialization(self, n_plants: int = 20, seed: int = 42) -> None:
        """Initialize ecosystem with random plant placements."""
        np.random.seed(seed)
        plant_types = list(self.plant_database.keys())

        for _ in range(n_plants):
            x = np.random.uniform(0, self.width)
            y = np.random.uniform(0, self.height)
            plant_type = np.random.choice(plant_types)
            if self.can_place_at(x, y, min_distance=2.0):
                self.add_plant(x, y, plant_type)

    def seed_initial_population(self, seed: int = 42, n_per_species: int = 2) -> None:
        """Place an initial seed population with deterministic species coverage."""
        np.random.seed(seed)
        species = list(self.plant_database.keys())
        anchors = [
            (self.width * 0.2, self.height * 0.2),
            (self.width * 0.8, self.height * 0.2),
            (self.width * 0.2, self.height * 0.8),
            (self.width * 0.8, self.height * 0.8),
        ]

        for i, plant_type in enumerate(species):
            cx, cy = anchors[i % len(anchors)]
            for _ in range(n_per_species):
                x = np.clip(cx + np.random.uniform(-8, 8), 0, self.width)
                y = np.clip(cy + np.random.uniform(-8, 8), 0, self.height)
                if self.can_place_at(x, y, min_distance=2.0):
                    self.add_plant(x, y, plant_type)
    
    def guided_initialization(self, contaminant_hotspots: List[Tuple[float, float]]) -> None:
        """Initialize ecosystem targeting contaminant hotspots with hyperaccumulators."""
        for hx, hy in contaminant_hotspots:
            # Place hyperaccumulator at hotspot
            self.add_plant(hx, hy, 'hyperaccumulator')
            
            # Surround with nitrogen fixers to boost soil
            for angle in np.linspace(0, 2*np.pi, 4, endpoint=False):
                r = 3.0
                x = hx + r * np.cos(angle)
                y = hy + r * np.sin(angle)
                self.add_plant(x, y, 'nitrogen_fixer')
            
            # Add nurse plants for structure
            for angle in np.linspace(0, 2*np.pi, 6, endpoint=False):
                r = 6.0
                x = hx + r * np.cos(angle)
                y = hy + r * np.sin(angle)
                self.add_plant(x, y, 'nurse_plant')
    
    def plot_ecosystem(self, title: str = '') -> None:
        """Visualize the ecosystem layout."""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        colors = {
            'hyperaccumulator': 'red',
            'nitrogen_fixer': 'green',
            'nurse_plant': 'blue',
            'pioneer': 'yellow',
        }
        
        for plant in self.plants:
            color = colors.get(plant.plant_type, 'gray')
            # Plant as circle with radius = canopy_radius
            circle = plt.Circle((plant.x, plant.y), plant.canopy_radius, 
                               color=color, alpha=0.6, label=plant.plant_type if plant == self.plants[0] else '')
            ax.add_patch(circle)
            # Fitness as text
            ax.text(plant.x, plant.y, f'{plant.fitness:.2f}', ha='center', va='center', fontsize=8)
        
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.set_title(f'{title} (n_plants={len(self.plants)}, time={self.time_step})')
        ax.legend()
        plt.tight_layout()
        return fig


def main():
    """Example: Design a phytoremediation garden."""
    
    print('=== Ecosystem Design Optimization ===\n')
    
    # Create simulator
    sim = EcosystemSimulator(width=100, height=100)
    seed = 42
    print(f'Initializing ecosystem using random seed {seed}...')
    sim.seed_initial_population(seed=seed, n_per_species=2)
    
    print(f'Initial population: {len(sim.plants)} plants')
    sim.capture_snapshot()  # Capture initial state
    sim.plot_ecosystem('Initial Ecosystem Design')
    plt.savefig('/tmp/ecosystem_initial.png')
    plt.close()
    
    # Simulate growth over time
    print('\nSimulating ecosystem dynamics...')
    for step in range(100):
        sim.simulate_step()
        if step % 20 == 0:
            avg_fitness = np.mean([p.fitness for p in sim.plants]) if sim.plants else 0
            print(f'  Step {step}: {len(sim.plants)} plants, avg_fitness={avg_fitness:.3f}')
    
    sim.plot_ecosystem('Final Ecosystem Design')
    plt.savefig('/tmp/ecosystem_final.png')
    plt.close()
    
    print(f'\nFinal population: {len(sim.plants)} plants')
    print('Population history:', sim.history[-10:])
    
    # Statistics
    type_counts = {}
    for plant in sim.plants:
        type_counts[plant.plant_type] = type_counts.get(plant.plant_type, 0) + 1
    print(f'Plant types: {type_counts}')
    avg_fitness = np.mean([p.fitness for p in sim.plants]) if sim.plants else 0
    print(f'Avg fitness: {avg_fitness:.3f}')
    
    # Save snapshots for visualization
    sim.save_snapshots('/tmp/ecosystem_snapshots.json')
    print('\nTo visualize: Open ecosystem_viewer.html in your browser')


if __name__ == '__main__':
    main()
