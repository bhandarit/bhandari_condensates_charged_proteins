import signac
from flow import environment

class RavenCluster(environment.DefaultSlurmEnvironment):
    hostname_pattern = r"rav"
    template="raven.sh"
    #mpi_cmd = "srun"
    
    @classmethod
    def _get_mpi_prefix(cls, operation, parallel):
        """Get the jsrun options based on directives.

        Parameters
        ----------
        operation : :class:`flow.project._JobOperation`
            The operation to be prefixed.
        parallel : bool
            If True, operations are assumed to be executed in parallel, which
            means that the number of total tasks is the sum of all tasks
            instead of the maximum number of tasks. Default is set to False.

        Returns
        -------
        str
            The prefix to be added to the operation's command.

        """
        #nranks = operation.directives.get("nranks")
        ngpu=operation.directives.get("ngpu")
        tpn = operation.directives.get("tasks_per_node")
        nnodes = operation.directives.get("nodes")
        
        #requires_prefix = (nranks > 1) | (tpn > 1) | (nnodes > 1)
        #requires_prefix = any(val is not None and val > 1 for val in [ngpu, tpn, nnodes])
        requires_prefix = (ngpu > 1) | (tpn > 1) | (nnodes > 1)

        if requires_prefix:
            return 'srun'
        else:
            return ''
