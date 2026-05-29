"""
Generate a standalone HTML viewer with embedded ecosystem snapshot data.
Usage: python generate_ecosystem_viewer.py
"""

import json
import re
import subprocess
from pathlib import Path


def generate_viewer_with_data(
    snapshots_path: str,
    output_path: str = 'ecosystem_viewer_standalone.html',
    template_path: str = 'ecosystem_viewer.html',
):
    """Generate HTML viewer with embedded snapshot data from the current viewer template."""

    # Load snapshots
    with open(snapshots_path, 'r') as f:
        snapshots = json.load(f)

    print(f'Loading {len(snapshots)} snapshots from {snapshots_path}')

    # Load the current viewer template and inject snapshot data
    with open(template_path, 'r') as f:
        template = f.read()

    rendered = re.sub(
        r'const snapshots = \[.*?\];',
        f'const snapshots = {json.dumps(snapshots)};',
        template,
        flags=re.S,
    )

    if rendered == template:
        raise RuntimeError(f'Could not replace snapshot data in template: {template_path}')

    with open(output_path, 'w') as f:
        f.write(rendered)

    print(f'Generated {output_path} from template {template_path}')
    print(f'Open in browser: file://{Path(output_path).absolute()}')

    return output_path


if __name__ == '__main__':
    snapshots_path = '/tmp/ecosystem_snapshots.json'
    output = generate_viewer_with_data(snapshots_path, 'ecosystem_viewer.html')
