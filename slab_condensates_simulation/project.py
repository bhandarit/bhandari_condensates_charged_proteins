import pickle
import signac
from flow import FlowProject, directives
import environment
import os
import sys
import numpy as np
import math
import importlib
import itertools
import gsd
import gsd.hoomd

try:
    here = os.path.dirname(__file__)
except NameError:
    here = os.getcwd()
sys.path.append(os.path.join(here, '..'))

project = signac.get_project()
project_path = os.getcwd()
with open(os.path.join(project_path, 'project_metadata.pickle'), 'rb') as file:
    project_metadata = pickle.load(file)

amino_threeName = ['Arg', 'Asp', 'Asn', 'Glu', 'Lys', 'His', 'Gln', 'Ser', 'Cys', 'Gly', 'Thr', 'Ala', 'Met', 'Tyr', 'Val', 'Trp', 'Leu', 'Ile', 'Pro', 'Phe']
amino_classes = ['R', 'D', 'N', 'E', 'K', 'H', 'Q', 'S', 'C', 'G', 'T', 'A', 'M', 'Y', 'V', 'W', 'L', 'I', 'P', 'F']
mw = [156.19, 115.09, 114.1, 129.11, 128.17, 137.14, 128.13, 87.08, 103.14, 57.05, 101.11, 71.07, 131.2, 163.18, 99.13, 186.22, 113.16, 113.16, 97.12, 147.18]
sigmas = [6.56, 5.58, 5.68, 5.92, 6.36, 6.08, 6.02, 5.18, 5.48, 4.5, 5.62, 5.04, 6.18, 6.46, 5.86, 6.78, 6.18, 6.18, 5.56, 6.36]
charge = [1, -1, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
calvados2_epsilon_lamdas = [0.730762476751717, 0.041604048060557, 0.425585900978771, 0.000693546096294, 0.179021173899058, 0.466366729055799, 0.393431855105604, 0.462541681161154, 0.561543509914178, 0.70588437336664, 0.371316297627396, 0.274329796904035, 0.53084811343375, 0.977461144934346, 0.208376960817448, 0.989376474037164, 0.644000500778223, 0.542362361067189, 0.359312657636464, 0.867235898206297]

eps = 0.8368 
charge_conversion_factor = 17.8

def get_pair_params(A, B, job):
    params = {'LJ': {}, 'WCA': {}, 'YKW': {}}

    def getEpsilonLJ(_A):
        return calvados2_epsilon_lamdas[amino_classes.index(_A)]

    def getSigma(_A):
        return sigmas[amino_classes.index(_A)]

    def getCharge(_A):
        return charge[amino_classes.index(_A)]

    if A in amino_classes and B in amino_classes:
        params['LJ'] = {
            'epsilon': 0.5 * (getEpsilonLJ(A) + getEpsilonLJ(B)) * eps,
            'sigma': 0.5 * (getSigma(A) + getSigma(B))
        }
        params.update({'LJ_rc': 2.5 * 0.5 * (getSigma(A) + getSigma(B))})

        params['WCA'] = {
            'epsilon': (1 - 0.5 * (getEpsilonLJ(A) + getEpsilonLJ(B))) * eps,
            'sigma': 0.5 * (getSigma(A) + getSigma(B))
        }
        params.update({'WCA_rc': 2 ** (1 / 6) * (0.5 * (getSigma(A) + getSigma(B)))})

        net_charge_A = getCharge(A)
        net_charge_B = getCharge(B)
        charge_AB = net_charge_A * net_charge_B * charge_conversion_factor

        if charge_AB == 0:
            params['YKW'] = {'epsilon': 0.0, 'kappa': job.sp.kappa}
            params.update({'YKW_rc': 0.0})
        else:
            params['YKW'] = {'epsilon': charge_AB, 'kappa': job.sp.kappa}
            params.update({'YKW_rc': 4 * (1/job.sp.kappa)})

    return params

def apply_bonded_ff(forces):
    bonded = forces['bond']
    bonded.params['A-A'] = dict(k=80.33, r0=3.8)

class Project(FlowProject):
    pass

file_names = project_metadata['filenames']

@Project.post.isfile('job_metadata.pickle')
@Project.post.isfile(file_names['init_single'])
@Project.operation(directives={"tasks_per_node": 1, "ngpu": 1, "nodes": 1})
def generate_single_job_metadata(job):
    import hoobas
    import hoomd
    metadata = {}

    sequence_name = project_metadata['fragment_names'][job.sp.fragmentID]
    chain_sequence = project_metadata['fragment_sequences'][sequence_name]

    base_chain = [hoobas.LinearChain.PolymerBySequence([x for x in chain_sequence], kuhn_length=3.8) for _ in range(125)]
    directory_path = '/ptmp/bhandarit/fus/fulllength_fus/condensates_fulllength/coordinates/'
    boxDim = [3000.0, 250.0, 250.0]
    hoomdBox = hoobas.SimulationDomain.EmptyBox(boxDim)
    baseInit = hoobas.Build.HOOMDBuilder(hoomdBox)
    chains = base_chain

    for i, chain in enumerate(chains):
        file_name = f'coordinates{i}.txt'
        coordinates_file_path = os.path.join(directory_path, file_name)
        if os.path.exists(coordinates_file_path):
            coordinates = np.loadtxt(coordinates_file_path)
            chain.positions = np.array(coordinates)
            baseInit.merge(chain)
    baseInit.build_finalize()

    sn = hoomd.snapshot.Snapshot()
    baseInit.set_snapshot(sn)
    
    if sn.bonds.N > 0:
        sn.bonds.types = ['A-A']
        sn.bonds.typeid[:] = [0] * len(sn.bonds.typeid)

    dev = hoomd.device.CPU()
    sim = hoomd.simulation.Simulation(device=dev)
    sim.create_state_from_snapshot(sn)

    gsd_writer = hoomd.write.GSD(filename=job.fn(file_names['init_single']),
                                 trigger=hoomd.trigger.Periodic(1),
                                 filter=hoomd.filter.All())
    sim.operations.writers.append(gsd_writer)

    sim.state.thermalize_particle_momenta(hoomd.filter.All(), kT=0.00831446262 * 280)
    sim.run(1)
    
    metadata.update({
        'name': sequence_name,
        'raw_sequence': chain_sequence,
        'bead_types': baseInit.bead_types
    })
    with open(job.fn('job_metadata.pickle'), 'wb') as file:
        pickle.dump(metadata, file)

def get_temperature_for_timestep(timestep):
    if 30e5 <= timestep < 35e5:
        return 220
    elif 35e5 <= timestep < 40e5:
        return 230
    elif 40e5 <= timestep < 45e5:
        return 240
    elif 45e5 <= timestep < 50e5:
        return 260
    else:
        return 280


@Project.pre.isfile('job_metadata.pickle')
@Project.pre.isfile(file_names['init_single'])
@Project.operation(directives={"tasks_per_node": 1, "ngpu": 1, "nodes": 1})
def run_simulation(job):
    import hoomd
    import hoomd.md

    trajectory_name = job.fn('trajectory.gsd')
    is_restart = os.path.exists(trajectory_name)

    dev = hoomd.device.GPU()
    sim = hoomd.simulation.Simulation(device=dev)

    if is_restart:
        sim.create_state_from_gsd(trajectory_name)
    else:
        sim.create_state_from_gsd(job.fn(file_names['init_single']))

    neighbor_list = hoomd.md.nlist.Tree(buffer=10.0, exclusions=('bond', '1-3'))

    with open(job.fn('job_metadata.pickle'), 'rb') as file:
        job_metadata = pickle.load(file)
    bead_types = job_metadata['bead_types']

    bonded_forces = {'bond': hoomd.md.bond.Harmonic()}
    apply_bonded_ff(bonded_forces)

    nonbonded_forces = {
        'LJ': hoomd.md.pair.LJ(neighbor_list, mode='shift'),
        'WCA': hoomd.md.pair.LJ(neighbor_list, mode='shift'),
        'YKW': hoomd.md.pair.Yukawa(neighbor_list, mode='shift')
    }

    for A in bead_types:
        for B in bead_types:
            params = get_pair_params(A, B, job)
            nonbonded_forces['LJ'].params[(A, B)] = params['LJ']
            nonbonded_forces['LJ'].r_cut[(A, B)] = params['LJ_rc']
            nonbonded_forces['WCA'].params[(A, B)] = params['WCA']
            nonbonded_forces['WCA'].r_cut[(A, B)] = params['WCA_rc']
            nonbonded_forces['YKW'].params[(A, B)] = params['YKW']
            nonbonded_forces['YKW'].r_cut[(A, B)] = params['YKW_rc']

    idt = 0.01
    integrator = hoomd.md.Integrator(dt=idt)
    sim.operations.integrator = integrator

    for _, f in itertools.chain(bonded_forces.items(), nonbonded_forces.items()):
        integrator.forces.append(f)

    nve = hoomd.md.methods.DisplacementCapped(filter=hoomd.filter.All(), maximum_displacement=0.02)
    langevin = hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=0.00831446262 * 280, default_gamma=0.01, default_gamma_r=(0.01, 0.01, 0.01))

    trajectory_writer = hoomd.write.GSD(filename=trajectory_name,
                                        trigger=hoomd.trigger.Periodic(100000),
                                        filter=hoomd.filter.All())
    sim.operations.writers.append(trajectory_writer)

    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    logger = hoomd.logging.Logger(categories=['scalar'])
    logger.add(sim, ['timestep', 'tps'])
    logger[('Temperature', '')] = (lambda: thermo.kinetic_temperature, 'scalar')
    logger[('Kinetic_Energy', '')] = (lambda: thermo.kinetic_energy, 'scalar')
    logger[('Total_Energy', '')] = (lambda: thermo.potential_energy + thermo.kinetic_energy, 'scalar')
    
    log_io = open(job.fn('log.log'), 'at')
    table_writer = hoomd.write.Table(trigger=hoomd.trigger.Periodic(100000),
                                     logger=logger,
                                     output=log_io,
                                     pretty=True)

    sim.operations.computes.append(thermo)
    sim.operations.writers.append(table_writer)

    if is_restart:
        integrator.methods = [nve]
        for dt in [0.001, 0.01, 0.01]:
            integrator.dt = dt
            sim.run(10000)
    else:
        integrator.methods = [nve]
        sim.run(3000000)
    integrator.methods = [langevin]

    while sim.timestep < 5e8:
        temp_K = get_temperature_for_timestep(sim.timestep)
        langevin.kT = 0.00831446262 * temp_K
        sim.run(100000)

if __name__ == "__main__":
    Project().main()

