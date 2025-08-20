import numpy as np
import scipy.signal as signal
from nilearn.glm.first_level.hemodynamic_models import spm_hrf, spm_time_derivative, spm_dispersion_derivative
from somato_rf import gauss1D 

from timecourse import stimulus_through_prf, \
    convolve_stimulus_dm, \
    generate_random_cosine_drifts, \
    generate_arima_noise, \
    filter_predictions, tdm_hrf
    

class Model(object):
    """Model

    Class that takes care of generating grids for pRF fitting and simulations
    """

    def __init__(self, stimulus):
        """__init__

        constructor for Model, takes stimulus object as argument

        Parameters
        ----------
        stimulus : PRFStimulus2D or PRFStimulusDD
            Stimulus object containing information about the stimulus,
            and the space in which it lives.

        """
        self.stimulus = stimulus

    def create_hrf(self, hrf_params, hrf_basis, normalize_hrf):
        """
        
        construct single or multiple HRFs        

        Parameters
        ----------
        hrf_params : TYPE, optional
            DESCRIPTION. The default is [1.0, 1.0, 0.0].

        Returns
        -------
        hrf : ndarray
            the hrf.

        """
        if hrf_basis.lower() == 'spm':
            hrf = np.array(
                [
                    np.ones_like(hrf_params[1], dtype='float32')*hrf_params[0] *
                    spm_hrf(
                        t_r=self.stimulus.TR,
                        oversampling=1,
                        time_length=40)[...,np.newaxis],
                    hrf_params[1] *
                    spm_time_derivative(
                        t_r=self.stimulus.TR,
                        oversampling=1,
                        time_length=40)[...,np.newaxis],
                    hrf_params[2] *
                    spm_dispersion_derivative(
                        t_r=self.stimulus.TR,
                        oversampling=1,
                        time_length=40)[...,np.newaxis]],
                        dtype='float32').sum(
                axis=0).T
        elif hrf_basis.lower() == 'tdm':

            hrf =  tdm_hrf(hrf_params[1],
                        t_r=self.stimulus.TR,
                        time_length=40)                  
            
        else:
            print("Unknown HRF basis. use spm or tdm. defaulting to spm")                    
            hrf = np.array(
                [
                    np.ones_like(hrf_params[1], dtype='float32')*hrf_params[0] *
                    spm_hrf(
                        t_r=self.stimulus.TR,
                        oversampling=1,
                        time_length=40)[...,np.newaxis],
                    hrf_params[1] *
                    spm_time_derivative(
                        t_r=self.stimulus.TR,
                        oversampling=1,
                        time_length=40)[...,np.newaxis],
                    hrf_params[2] *
                    spm_dispersion_derivative(
                        t_r=self.stimulus.TR,
                        oversampling=1,
                        time_length=40)[...,np.newaxis]],
                        dtype='float32').sum(
                axis=0).T
            
            
        if normalize_hrf:
            for i in range(hrf.shape[0]):
                hrf[i] /= np.max(hrf[i])
           

        return hrf
    
    def convolve_timecourse_hrf(self, tc, hrf):
        """
        
        Convolve neural timecourses with single or multiple hrfs.

        Parameters
        ----------
        tc : ndarray, 1D or 2D
            The timecourse(s) to be convolved.
        hrf : ndarray, 1D or 2D
            The HRF. Can be single, or a different one for each timecourse.

        Returns
        -------
        convolved_tc : ndarray
            Convolved timecourse.

        """
        #scipy fftconvolve does not have padding options so doing it manually
        pad_length = 20
        pad = np.tile(tc[:,0], (pad_length,1)).T
        padded_tc = np.hstack((pad,tc))
        
        
        if hrf.shape[0]>1:           
            assert hrf.shape[0] == tc.shape[0], f"{hrf.shape[0]} HRFs provided vs {tc.shape[0]} timecourses"
            median_hrf = np.median(hrf, axis=0).reshape(1,-1)
            if np.all([np.allclose(median_hrf, single_hrf.reshape(1,-1)) for single_hrf in hrf]):             
                
                convolved_tc = signal.fftconvolve(padded_tc, median_hrf, axes=(-1))[..., pad_length:tc.shape[-1]+pad_length]
                
            else:                 
                convolved_tc = np.zeros_like(tc)
                
                for n_ in range(hrf.shape[0]):
                    convolved_tc[n_,:] = signal.fftconvolve(padded_tc[n_,:],hrf[n_,:])[..., pad_length:tc.shape[-1]+pad_length] 
                    
        else:
            convolved_tc = signal.fftconvolve(padded_tc, hrf, axes=(-1))[..., pad_length:tc.shape[-1]+pad_length] 

        return convolved_tc

    def create_drifts_and_noise(self,
                                drift_ranges=[[0, 0]],
                                noise_ar=None,
                                noise_ma=(1, 0.0),
                                noise_amplitude=1.0):
        """add_drifs_and_noise

        creates noise and drifts of size equal to the predictions

        Parameters
        ----------
        drift_ranges : list of 2-lists of floats, optional
            specifies the lower- and upper bounds of the  ranges
            of each of the discrete cosine low-pass components
            to be generated
        noise_ar : 2x2 list.
            argument passed to timecourse.generate_arima_noise
            (the default is None, for no noise)
        noise_amplitude : float, optional

        """
        assert hasattr(
            self, 'predictions'), "please first create the grid to which to add noise"
        self.random_drifts = generate_random_cosine_drifts(
            dimensions=self.predictions.shape, amplitude_ranges=drift_ranges)
        if noise_ar is not None:
            self.random_noise = generate_arima_noise(
                ar=noise_ar, ma=noise_ma, dimensions=self.predictions.shape) * noise_amplitude
        else:
            self.random_noise = np.zeros_like(self.predictions)


class Iso1DGaussianModel(Model):
    """Iso1DGaussianModel
    One-dimensional Gaussian model across digits (x-dimension only).
    """

    def __init__(self,
                 stimulus,
                 hrf=[1.0, 1.0, 0.0],
                 filter_predictions=False,
                 filter_type='dc',
                 filter_params={},
                 normalize_RFs=False,
                 hrf_basis='SPM',
                 normalize_hrf=False):
        """__init__ for Iso1DGaussianModel

        constructor, sets up stimulus and hrf for this Model

        Parameters
        ----------
        stimulus : PRFStimulus1D
            Stimulus object specifying the information about the stimulus,
            and the space in which it lives.
        hrf : string, list or numpy.ndarray, optional
            HRF shape for this Model.
            Can be 'direct', which implements nothing (for eCoG or later convolution),
            a list or array of 3, which are multiplied with the three spm HRF basis functions,
            and an array already sampled on the TR by the user.
            (the default is None, which implements standard spm HRF)
        filter_predictions : boolean, optional
            whether to high-pass filter the predictions, default False
        filter_type, filter_params : see timecourse.py
        normalize_RFs : whether or not to normalize the RF volumes (generally not needed).
        """
        super().__init__(stimulus)


        self.hrf_basis = hrf_basis
        self.normalize_hrf = normalize_hrf

        # HRF stuff
        if isinstance(hrf, str):
            if hrf == 'direct':  # for use with anything like eCoG with instantaneous irf
                self.hrf = 'direct'
                #self.stimulus.convolved_design_matrix = np.copy(stimulus.design_matrix)
            
        else:
            # some specific hrf with spm basis set
            if ((isinstance(hrf, list)) or (isinstance(hrf, np.ndarray))) and len(hrf) == 3:
                
                self.hrf_params = np.copy(hrf)
                
                if hrf[0] == 1: 
                    self.hrf = self.create_hrf(hrf_params=hrf, hrf_basis=self.hrf_basis, normalize_hrf=self.normalize_hrf)
                else:
                    print("WARNING: hrf[0] is not 1. this will confound it with amplitude\
                          parameters. consider setting it to 1 unless you are absolutely sure of what you are doing.\
                          this will also prevent you from fitting the HRF.")
                    self.hrf = self.create_hrf(hrf_params=hrf, hrf_basis=self.hrf_basis, normalize_hrf=self.normalize_hrf)
                    
            # some specific hrf already defined at the TR (!)
            # elif isinstance(hrf, np.ndarray) and len(hrf) > 3:
            elif isinstance(hrf, np.ndarray) and hrf.shape[0] == 1 and hrf.shape[1] > 3:
                self.hrf = np.copy(hrf)
        
        
            #self.stimulus.convolved_design_matrix = convolve_stimulus_dm(
            #    stimulus.design_matrix, hrf=self.hrf)

        # filtering and other stuff
        self.filter_predictions = filter_predictions
        self.filter_type = filter_type
        
        #settings for filter
        self.filter_params = filter_params
        
        #adding stimulus parameters
        self.filter_params['task_lengths'] = self.stimulus.task_lengths
        self.filter_params['task_names'] = self.stimulus.task_names
        self.filter_params['late_iso_dict'] = self.stimulus.late_iso_dict
      
        #normalizing RFs to have volume 1
        self.normalize_RFs = normalize_RFs

    def create_grid_predictions(self,
                                mu_x,
                                size,
                                hrf_1=None,
                                hrf_2=None):
        """create_predictions

        creates predictions for a given set of parameters

        see return_prediction

        Parameters
        ----------

        """


        n_predictions = len(mu_x)

        if hrf_1 is not None and hrf_2 is not None:
            if not hasattr(hrf_1, 'shape') and not hasattr(hrf_2, 'shape'):
                hrf_1 = hrf_1 * np.ones(n_predictions)
                hrf_2 = hrf_2 * np.ones(n_predictions)

        
        prediction_params = [mu_x,
                            size,
                            1.0*np.ones(n_predictions),
                            0.0*np.ones(n_predictions),                                     
                            hrf_1,
                            hrf_2]
        
        return self.return_prediction(*prediction_params).astype('float32')
    
    def return_prediction(self,
                                 mu_x,
                                 size,
                                 beta,
                                 baseline,
                                 hrf_1=None,
                                 hrf_2=None):
        """return_prediction

        returns the prediction for a single set of parameters.
        As this is to be used during iterative search, it also
        has arguments beta and baseline.

        Parameters
        ----------
        mu_x : float
            x-position of pRF
        mu_y : float
            y-position of pRF
        size : float
            size of pRF
        beta : float
            amplitude of pRF
        baseline : float
            baseline of pRF
        hrf_1, hrf_2 : floats, optional
            if specified, will be used to create HRF.

        Returns
        -------
        numpy.ndarray
            single prediction given the model
        """
        if hrf_1 is None or hrf_2 is None:
            current_hrf = self.hrf
        else:
            current_hrf = self.create_hrf([1.0, hrf_1, hrf_2], hrf_basis=self.hrf_basis, normalize_hrf=self.normalize_hrf)

        # create the single rf
        rf = np.rot90(gauss1D(x=self.stimulus.x_coordinates[..., np.newaxis],
                              mu=(mu_x),
                              sigma=size,
                              normalize_RFs=self.normalize_RFs).T, axes=(1,2))

        dm = self.stimulus.design_matrix

        if type(current_hrf) == str:
            if current_hrf == 'direct':
                tc = stimulus_through_prf(rf, dm, self.stimulus.dx)
        else:
            tc = self.convolve_timecourse_hrf(stimulus_through_prf(rf, dm, self.stimulus.dx), current_hrf)
        

        if not self.filter_predictions:
            return baseline[..., np.newaxis] + beta[..., np.newaxis] * tc
        else:
            return baseline[..., np.newaxis] + beta[..., np.newaxis] * filter_predictions(
                tc,
                self.filter_type,
                self.filter_params)



        
        