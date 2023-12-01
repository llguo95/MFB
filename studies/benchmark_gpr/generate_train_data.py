import f3dasm
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from mfb.functions.fidelity_augmentors import Scale, NoiseInterpolator

def scale_factor(input_row: np.ndarray) -> np.ndarray:
    input_row_scaled = 4. * input_row - 1.
    return input_row_scaled

def train_data_single_fidelity(log, dimensionality, sampler, fun):

    ## Generate training samples with the sampler
    number_of_samples = int(5 ** dimensionality)
    # log.info("NUMBER OF SF SAMPLES = %d" % number_of_samples)

    train_data: f3dasm.ExperimentData = sampler.get_samples(numsamples=number_of_samples)
    fun(train_data)

    ## Extracting output data for scaling
    train_y = train_data.get_output_data().values

    ## Scaling the training data output
    scaler = StandardScaler()
    scaler.fit(train_y)
    train_y_scaled = scaler.transform(train_y)

    ## Scaled data added to the training data
    train_data.add_output(output=train_y_scaled)

    return train_data, scaler

def train_data_multi_fidelity_noise(log, aug_type, aug_coeff_lf, hf_fraction_replaced, dimensionality, sampler, fun,):

    n_lf = int(np.ceil(hf_fraction_replaced * 5 * 5 ** dimensionality)) # int(config.hyperparameters.number_of_lf_samples)
    n_hf = int(np.ceil((1 - hf_fraction_replaced) * 5 ** dimensionality)) # int(np.ceil(config.hyperparameters.number_of_hf_samples))
    # log.info("NUMBER OF LF SAMPLES = %d" % n_lf)
    # log.info("NUMBER OF HF SAMPLES = %d" % n_lf)

    train_data = []
    for fid_no, (aug_coeff, samp_no) in enumerate(zip([aug_coeff_lf, 1.], [n_lf, n_hf])):
        
        ## Generate training samples of the current fidelity with the sampler
        train_data_fid = sampler.get_samples(numsamples=samp_no)

        fun(train_data_fid) 

        ## Extracting output data for scaling
        train_y = train_data_fid.get_output_data().values

        ## Scaling the training data output (low fidelity only)
        if fid_no == 0:
            scaler = StandardScaler()
            scaler.fit(train_y)
        train_y_scaled = scaler.transform(train_y)

        if aug_type == 'noise':
            ## Define augmentor to create artificial data fidelities
            noise_interpolator: f3dasm.functions.Augmentor = NoiseInterpolator(aug_coeff=aug_coeff, noise_var=1.)

            ## Augment the scaled training features
            train_y_scaled = noise_interpolator.augment(train_y_scaled.copy())
        
        else:
            ## Extracting output data for augmenting
            train_x = train_data_fid.get_input_data().values

            ## Define augmentor to create artificial data fidelities
            scale: f3dasm.functions.Augmentor = Scale(aug_coeff=aug_coeff, scale_factor=scale_factor)

            ## Augment the scaled training features
            train_y_scaled = scale.augment(input_row=train_x, output_row=train_y_scaled.copy())

        ## Scaled data added to the training data
        train_data_fid.add_output(output=train_y_scaled)

        train_data.append(train_data_fid)

    return train_data, scaler