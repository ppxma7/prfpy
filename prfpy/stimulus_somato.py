import numpy as np

class PRFStimulus1D(object):
    """PRFStimulus1D

    Minimal visual 1-dimensional pRF stimulus class, 
    which takes an input design matrix and sets up its real-world dimensions.

    """

    def __init__(self,
                 design_matrix,
                 mapping,
                 TR,
                 task_lengths=None,
                 task_names=None,
                 late_iso_dict=None,
                 **kwargs):
        """__init__


        Parameters
        ----------
        design_matrix : numpy.ndarray
            a 2D matrix (M by t). 
            represents inputs in an encoding space evolving over time (time is last dimension)
        mapping : numpy.ndarray, np.float
            for each of the columns in design_matrix, the value in the encoding dimension
            for example, in a numerosity experiment these would be the numerosity of presented stimuli
        TR : float
            Repetition time, in seconds
        task_lengths : list of ints, optional
            If there are multiple tasks, specify their lengths in TRs. The default is None.
        task_names : list of str, optional
            Task names. The default is None.
        late_iso_dict : dict, optional 
            Dictionary whose keys correspond to task_names. Entries are ndarrays
            containing the TR indices used to compute the BOLD baseline for each task.
            The default is None.

        """
        self.design_matrix = design_matrix
        self.mapping = mapping
        self.TR = TR
        
        # other potentially useful stimulus properties
        self.task_lengths = task_lengths
        self.task_names = task_names
        self.late_iso_dict = late_iso_dict