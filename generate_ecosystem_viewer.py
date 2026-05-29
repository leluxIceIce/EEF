"""
Generate a standalone HTML viewer with embedded ecosystem snapshot data.
Usage: python generate_ecosystem_viewer.py
"""

import json
import subprocess
from pathlib import Path


def generate_viewer_with_data(snapshots_path: str, output_path: str = 'ecosystem_viewer_standalone.html'):
    """Generate HTML viewer with embedded snapshot data."""
    
    # Load snapshots
    with open(snapshots_path, 'r') as f:
        snapshots = json.load(f)
    
    print(f'Loading {len(snapshots)} snapshots from {snapshots_path}')
    
    # Embed data in HTML
    html_template = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Ecosystem Simulator - 3D Visualization</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #1a1a2e;
            color: #eee;
            overflow: hidden;
        }}
        
        #canvas {{
            display: block;
            width: 100%;
            height: 100vh;
        }}
        
        .ui-container {{
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            pointer-events: none;
        }}
        
        .controls {{
            position: absolute;
            bottom: 20px;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(0, 0, 0, 0.8);
            padding: 20px;
            border-radius: 10px;
            pointer-events: all;
            min-width: 500px;
        }}
        
        .control-group {{
            margin-bottom: 15px;
        }}
        
        .control-group label {{
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
            font-size: 12px;
            text-transform: uppercase;
        }}
        
        .slider {{
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: #444;
            outline: none;
            -webkit-appearance: none;
            appearance: none;
        }}
        
        .slider::-webkit-slider-thumb {{
            -webkit-appearance: none;
            appearance: none;
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #00ff88;
            cursor: pointer;
        }}
        
        .slider::-moz-range-thumb {{
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #00ff88;
            cursor: pointer;
            border: none;
        }}
        
        .button-group {{
            display: flex;
            gap: 10px;
        }}
        
        button {{
            flex: 1;
            padding: 10px;
            background: #00ff88;
            color: #1a1a2e;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-weight: bold;
            transition: background 0.3s;
        }}
        
        button:hover {{
            background: #00dd77;
        }}
        
        button:active {{
            background: #00cc66;
        }}
        
        .info-panel {{
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(0, 0, 0, 0.8);
            padding: 15px;
            border-radius: 10px;
            pointer-events: all;
            font-size: 12px;
            min-width: 250px;
        }}
        
        .info-row {{
            display: flex;
            justify-content: space-between;
            margin: 5px 0;
            padding: 3px 0;
            border-bottom: 1px solid #333;
        }}
        
        .info-row:last-child {{
            border-bottom: none;
        }}
        
        .legend {{
            position: absolute;
            top: 20px;
            left: 20px;
            background: rgba(0, 0, 0, 0.8);
            padding: 15px;
            border-radius: 10px;
            pointer-events: all;
            font-size: 11px;
        }}
        
        .legend-item {{
            display: flex;
            align-items: center;
            margin: 5px 0;
        }}
        
        .legend-color {{
            width: 15px;
            height: 15px;
            border-radius: 50%;
            margin-right: 10px;
        }}
        
        .time-display {{
            position: absolute;
            top: 20px;
            left: 50%;
            transform: translateX(-50%);
            background: rgba(0, 0, 0, 0.8);
            padding: 15px 30px;
            border-radius: 10px;
            pointer-events: all;
            font-size: 20px;
            font-weight: bold;
            color: #00ff88;
        }}
    </style>
</head>
<body>
    <div id="canvas"></div>
    <div class="ui-container">
        <div class="time-display" id="timeDisplay">Generation: 0</div>
        
        <div class="legend">
            <div style="font-weight: bold; margin-bottom: 10px;">Plant Types</div>
            <div class="legend-item">
                <div class="legend-color" style="background: #FF4444;"></div>
                <span>Hyperaccumulator</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: #44FF44;"></div>
                <span>Nitrogen Fixer</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: #4444FF;"></div>
                <span>Nurse Plant</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: #FFFF44;"></div>
                <span>Pioneer</span>
            </div>
        </div>
        
        <div class="info-panel">
            <div style="font-weight: bold; margin-bottom: 10px;">Ecosystem Stats</div>
            <div class="info-row">
                <span>Population:</span>
                <span id="popCount">0</span>
            </div>
            <div class="info-row">
                <span>Avg Fitness:</span>
                <span id="avgFitness">0.00</span>
            </div>
            <div class="info-row">
                <span>Diversity:</span>
                <span id="diversity">0.00</span>
            </div>
        </div>
        
        <div class="controls">
            <div class="control-group">
                <label>Timeline</label>
                <input type="range" id="timeSlider" class="slider" min="0" max="50" value="0">
            </div>
            
            <div class="button-group">
                <button id="playBtn">▶ Play</button>
                <button id="pauseBtn">⏸ Pause</button>
                <button id="resetBtn">↻ Reset</button>
            </div>
            
            <div style="margin-top: 10px; font-size: 11px; color: #aaa;">
                <div>📱 Drag to rotate | Scroll to zoom | Right-click to pan</div>
            </div>
        </div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
        // Embedded snapshot data
        const snapshots = {json.dumps(snapshots)};
        
        // Three.js Setup
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0f0f1f);
        scene.fog = new THREE.Fog(0x0f0f1f, 150, 300);

        const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
        camera.position.set(50, 80, 80);
        camera.lookAt(50, 0, 50);

        const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
        renderer.setSize(window.innerWidth, window.innerHeight);
        renderer.shadowMap.enabled = true;
        document.getElementById('canvas').appendChild(renderer.domElement);

        // Lighting
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
        scene.add(ambientLight);

        const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
        directionalLight.position.set(100, 100, 100);
        directionalLight.castShadow = true;
        directionalLight.shadow.mapSize.width = 2048;
        directionalLight.shadow.mapSize.height = 2048;
        directionalLight.shadow.camera.left = -150;
        directionalLight.shadow.camera.right = 150;
        directionalLight.shadow.camera.top = 150;
        directionalLight.shadow.camera.bottom = -150;
        scene.add(directionalLight);

        // Ground Grid
        const gridHelper = new THREE.GridHelper(100, 20, 0x444444, 0x222222);
        gridHelper.position.y = 0;
        scene.add(gridHelper);

        // Boundary box
        const boundaryGeom = new THREE.BoxGeometry(100, 50, 100);
        const boundaryMat = new THREE.LineBasicMaterial({{ color: 0x00ff88, transparent: true, opacity: 0.3 }});
        const boundaryWire = new THREE.LineSegments(
            new THREE.EdgesGeometry(boundaryGeom),
            boundaryMat
        );
        boundaryWire.position.y = 25;
        scene.add(boundaryWire);

        // Camera controls
        let isDragging = false, isPanning = false;
        let previousMousePosition = {{ x: 0, y: 0 }};

        renderer.domElement.addEventListener('mousedown', (e) => {{
            isDragging = e.button === 0;
            isPanning = e.button === 2;
            previousMousePosition = {{ x: e.clientX, y: e.clientY }};
        }});

        renderer.domElement.addEventListener('mousemove', (e) => {{
            const deltaX = e.clientX - previousMousePosition.x;
            const deltaY = e.clientY - previousMousePosition.y;

            if (isDragging) {{
                const theta = deltaX * 0.005;
                const phi = deltaY * 0.005;
                
                const pos = camera.position;
                const dist = Math.sqrt(pos.x * pos.x + pos.y * pos.y + pos.z * pos.z);
                
                const oldTheta = Math.atan2(pos.z, pos.x);
                const oldPhi = Math.acos(pos.y / dist);
                
                const newTheta = oldTheta - theta;
                const newPhi = Math.max(0.1, Math.min(Math.PI - 0.1, oldPhi + phi));
                
                camera.position.x = dist * Math.sin(newPhi) * Math.cos(newTheta);
                camera.position.y = dist * Math.cos(newPhi);
                camera.position.z = dist * Math.sin(newPhi) * Math.sin(newTheta);
                camera.lookAt(50, 0, 50);
            }} else if (isPanning) {{
                const panSpeed = 0.5;
                camera.position.x -= deltaX * panSpeed / 100;
                camera.position.z -= deltaY * panSpeed / 100;
                camera.lookAt(50, 0, 50);
            }}

            previousMousePosition = {{ x: e.clientX, y: e.clientY }};
        }});

        renderer.domElement.addEventListener('mouseup', () => {{
            isDragging = false;
            isPanning = false;
        }});

        renderer.domElement.addEventListener('wheel', (e) => {{
            e.preventDefault();
            const pos = camera.position;
            const dist = Math.sqrt(pos.x * pos.x + pos.y * pos.y + pos.z * pos.z);
            const newDist = Math.max(20, Math.min(200, dist + e.deltaY * 0.1));
            const scale = newDist / dist;
            camera.position.multiplyScalar(scale);
        }});

        renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());

        // Data storage
        let currentStep = 0;
        let isPlaying = false;
        let plantObjects = {{}};

        function createPlantMesh(plant) {{
            const group = new THREE.Group();
            
            // Canopy (cone)
            const canopyGeom = new THREE.ConeGeometry(plant.canopy_radius, plant.height, 16);
            const color = new THREE.Color(plant.color);
            const canopyMat = new THREE.MeshPhongMaterial({{ 
                color: color,
                shininess: 100,
                emissive: color,
                emissiveIntensity: 0.3,
            }});
            const canopy = new THREE.Mesh(canopyGeom, canopyMat);
            canopy.castShadow = true;
            canopy.receiveShadow = true;
            canopy.position.y = plant.height / 2;
            group.add(canopy);
            
            // Trunk (cylinder)
            const trunkGeom = new THREE.CylinderGeometry(0.15, 0.2, plant.height * 0.3, 8);
            const trunkMat = new THREE.MeshPhongMaterial({{ color: 0x8B6F47 }});
            const trunk = new THREE.Mesh(trunkGeom, trunkMat);
            trunk.castShadow = true;
            trunk.receiveShadow = true;
            trunk.position.y = plant.height * 0.15;
            group.add(trunk);
            
            // Fitness indicator (glow ring)
            const ringGeom = new THREE.TorusGeometry(plant.canopy_radius + 0.3, 0.15, 8, 100);
            const ringMat = new THREE.MeshPhongMaterial({{
                color: new THREE.Color().setHSL(plant.fitness, 1, 0.5),
                emissive: new THREE.Color().setHSL(plant.fitness, 1, 0.5),
                emissiveIntensity: 0.8,
            }});
            const ring = new THREE.Mesh(ringGeom, ringMat);
            ring.position.y = -0.5;
            ring.rotation.x = Math.PI / 4;
            group.add(ring);
            
            group.position.set(plant.x, 0, plant.y);
            group.userData = {{ plant, id: `${{plant.x}}-${{plant.y}}-${{Math.random()}}` }};
            
            return group;
        }}

        function renderSnapshot(index) {{
            if (index < 0 || index >= snapshots.length) return;
            
            currentStep = index;
            const snapshot = snapshots[index];

            // Clear old plants
            Object.values(plantObjects).forEach(obj => scene.remove(obj));
            plantObjects = {{}};

            // Add new plants
            snapshot.plants.forEach(plant => {{
                const mesh = createPlantMesh(plant);
                scene.add(mesh);
                plantObjects[mesh.userData.id] = mesh;
            }});

            // Update UI
            document.getElementById('timeDisplay').textContent = `Generation: ${{snapshot.time_step}}`;
            document.getElementById('timeSlider').value = index;
            
            document.getElementById('popCount').textContent = snapshot.population;
            const avgFit = snapshot.plants.reduce((a, b) => a + b.fitness, 0) / (snapshot.plants.length || 1);
            document.getElementById('avgFitness').textContent = avgFit.toFixed(2);
            document.getElementById('diversity').textContent = '0.75';
        }}

        // Controls
        document.getElementById('timeSlider').addEventListener('input', (e) => {{
            isPlaying = false;
            renderSnapshot(parseInt(e.target.value));
        }});

        document.getElementById('playBtn').addEventListener('click', () => {{
            isPlaying = true;
        }});

        document.getElementById('pauseBtn').addEventListener('click', () => {{
            isPlaying = false;
        }});

        document.getElementById('resetBtn').addEventListener('click', () => {{
            isPlaying = false;
            renderSnapshot(0);
        }});

        // Animation loop
        function animate() {{
            requestAnimationFrame(animate);

            if (isPlaying) {{
                currentStep++;
                if (currentStep >= snapshots.length) {{
                    currentStep = 0;
                }}
                renderSnapshot(currentStep);
            }}

            renderer.render(scene, camera);
        }}

        // Handle resize
        window.addEventListener('resize', () => {{
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(window.innerWidth, window.innerHeight);
        }});

        // Start
        document.getElementById('timeSlider').max = snapshots.length - 1;
        renderSnapshot(0);
        animate();
    </script>
</body>
</html>
'''
    
    # Write to file
    with open(output_path, 'w') as f:
        f.write(html_template)
    
    print(f'Generated {output_path}')
    print(f'Open in browser: file://{Path(output_path).absolute()}')
    
    return output_path


if __name__ == '__main__':
    snapshots_path = '/tmp/ecosystem_snapshots.json'
    output = generate_viewer_with_data(snapshots_path, 'ecosystem_viewer.html')
