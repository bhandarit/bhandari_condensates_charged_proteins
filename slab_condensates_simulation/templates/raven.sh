#!/bin/bash -l
# Standard output and error:
#SBATCH -o ./job.out.%j
#SBATCH -e ./job.err.%j
# Initial working directory:
#SBATCH -D ./
# Job name
#SBATCH -J test_gpu

{% extends "slurm.sh" %}
{% block tasks %}
{% set nodes = operations|map(attribute='directives.nodes')|default(1, true)|max %}
{% set tasks_per_node = operations|map(attribute='directives.tasks_per_node')|default(1, true)|max %}
{% set ngpu = operations|map(attribute='directives.ngpu')|default(0, true)|max %}


#SBATCH --gres=gpu:{{ ngpu }}
#SBATCH --nodes={{ nodes }}
#SBATCH --ntasks-per-node={{ tasks_per_node }}
#SBATCH --mem=5000
#SBATCH --mail-type=none
#SBATCH --mail-user=bhandarit@mpip-mainz.mpg.de
#SBATCH --time=20:00:00
{% endblock tasks %}
{% block project_header %}
cd {{project.path}}
module load hoomd/4.6
module load hoobas
{% endblock project_header %}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
{% for operation in operations %}
srun --mpi=pmi2 {{ operation.cmd }}
{% endfor %}
