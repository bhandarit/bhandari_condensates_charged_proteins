import numpy as np
import gsd.hoomd
import os

def align_chain_to_xy(positions):
    """Align the chain so that its end-to-end vector lies in the XY plane."""
    vec = positions[-1] - positions[0]
    vec_xy = vec.copy()
    vec_xy[2] = 0  # Project to XY plane

    norm_vec = vec / np.linalg.norm(vec)
    norm_vec_xy = vec_xy / np.linalg.norm(vec_xy)

    axis = np.cross(norm_vec, norm_vec_xy)
    angle = np.arccos(np.clip(np.dot(norm_vec, norm_vec_xy), -1.0, 1.0))

    if np.linalg.norm(axis) < 1e-6:
        return positions  # Already aligned

    axis = axis / np.linalg.norm(axis)

    # Rodrigues' rotation formula
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)

    centered = positions - positions[0]
    rotated = np.dot(centered, R.T) + positions[0]
    return rotated

# Load the single chain from a GSD trajectory frame
traj = gsd.hoomd.open("//ptmp/bhandarit/fus/fulllength_fus/single-chain/workspace/0ced736572ce99f6adf84c467c4acba7/trajectory.gsd", 'r')
single_frame = traj[90]
single_chain_positions = single_frame.particles.position

# Align the chain to the XY plane
aligned_chain_positions = align_chain_to_xy(single_chain_positions)

# Set up the simulation box dimensions
box_size_x, box_size_y, box_size_z = 100.0, 250.0, 250.0
nx, ny, nz = 5,5,5  # Number of chains along each axis

margin_y = 10.0  # Margin on y-axis
margin_z = 10.0  # Margin on z-axis

usable_x = box_size_x
usable_y = box_size_y - 2 * margin_y
usable_z = box_size_z - 2 * margin_z

spacing_x = usable_x / (nx - 1) if nx > 1 else 0
spacing_y = usable_y / (ny - 1) if ny > 1 else 0
spacing_z = usable_z / (nz - 1) if nz > 1 else 0

# Create output directory
output_directory = "coordinates"
os.makedirs(output_directory, exist_ok=True)

# Arrange chains in a perfect 3D grid (no offsets)
chain_index = 0
for i in range(nx):
    for j in range(ny):
        for k in range(nz):
            # Compute base positions
            x = -box_size_x / 2 + i * spacing_x
            y = -box_size_y / 2 + margin_y + j * spacing_y
            z = -box_size_z / 2 + margin_z + k * spacing_z

            shift = np.array([x, y, z])

            # Remove margin offset for placement
            chain_positions = aligned_chain_positions + shift - np.array([0.0, margin_y, margin_z])

            # Write coordinates to file
            output_file = os.path.join(output_directory, f"coordinates{chain_index}.txt")
            np.savetxt(output_file, chain_positions, fmt="%.6f", header="x y z")
            chain_index += 1

