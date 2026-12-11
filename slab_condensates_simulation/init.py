import signac
import numpy as np

# Get an existing project (or initialize a new one with init_project()
project = signac.init_project()

# Initialize an empty list to store the initial values for the jobs
initial_values = []

# Define the number of fragments and the kappa values
num_fragments = 1
kappa_values = np.linspace(0.04, 0.3, 10)  # Generate 10 evenly spaced kappa values between 0.0 and 40.0

# Generate job combinations (fragmentID and kappa)
for fid in range(num_fragments):
    for kappa in kappa_values:
        initial_values.append({'fragmentID': fid, 'kappa': kappa})

# Initialize jobs based on the combinations in initial_values
for job in initial_values:
    project.open_job(job).init()

