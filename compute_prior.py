import os, argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import tensorflow as tf

from models import conv_net

parser = argparse.ArgumentParser()
parser.add_argument('-run', default=0, help='num_run', type=int)

parser.add_argument('-train_day', default=0, help='day to train', type=int)
parser.add_argument('-test_day', default=1, help='days to test', type=int) # TODO: Change to list of days
parser.add_argument('-experiment_name', default='test_experiment', help='' ,type=str)
#parser.add_argument('-use_last_posterior', default=False, help='use the last posterior as prior', type=bool)

parser.add_argument('-num_clients', default=10, help="number of clients", type=int)
parser.add_argument('-num_examples', default=100, help="number of examples per device", type=int)

parser.add_argument('-sigma', default=1, help='sets sigma of prior', type=float)
parser.add_argument('-iterations', default=300, help="number of epochs", type=int)
parser.add_argument('-burn_in', default=0, help="burn-in period", type=int)

parser.add_argument('-lr', default=0.1, help='sets the learning rate', type=float)
#parser.add_argument('-batch_size', default=100, help='batch size', type=int)
args = parser.parse_args()


# Save metrics and losses
PATH_MODELS = Path(f'results/bayesian-lr-{args.lr}-iter-{args.iterations}-num_clients-{args.num_clients}-sigma-{args.sigma}') / \
                     args.experiment_name / f'run_{args.run}' / f'train_day_{args.train_day}-test_day_{args.test_day}' / 'models'


if __name__ == '__main__':
    print(f'Computing prior for the next day ({args.train_day+1}) from the current posterior {args.train_day}...')
    # Create an iterator over the model's trainable variables 
    # Compute mean and standard deviation for each weight based on the saved models
    #folder = 'results/models/bayesian-lr-0.0001-iter-5-num_clients-10-sigma-1.0-run-0'

    model_files = [name for name in os.listdir(PATH_MODELS) if 'std' not in name and 'mean' not in name]
    print(model_files)

    architecture_mean = conv_net(ii=None, input_size=(256, 63, 1), num_outputs=10)
    architecture_std = deepcopy(architecture_mean)

    # Store the mean and standard deviation for each weight
    model_mean = [np.zeros_like(weight.numpy()) for weight in architecture_mean.trainable_variables if
                        'normalization' not in weight.name]
    model_std = [np.zeros_like(weight.numpy()) for weight in architecture_std.trainable_variables if
                        'normalization' not in weight.name]

    for model_file in model_files:
        model = tf.keras.models.load_model(os.path.join(PATH_MODELS, model_file))
        for id, weight in enumerate(model.trainable_variables):
            if 'normalization' not in weight.name:
                model_mean[id] += weight.numpy()
                model_std[id] += weight.numpy()**2

    for id, weight in enumerate(model_mean):
        model_mean[id] /= len(model_files)
        model_std[id] = np.sqrt(model_std[id] / len(model_files) - model_mean[id]**2)


    # Save the mean and standard deviation for each weight
    cont = 0
    for id, weight in enumerate(architecture_mean.trainable_variables):
        if 'normalization' not in weight.name:
            architecture_mean.trainable_variables[id].assign(deepcopy(model_mean[cont]))
            architecture_std.trainable_variables[id].assign(deepcopy(model_std[cont]))
            cont += 1

    architecture_mean.save(f'{PATH_MODELS}/model_mean.h5')
    architecture_std.save(f'{PATH_MODELS}/model_std.h5')

