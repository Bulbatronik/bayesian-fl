from math import log
import os
import time
import argparse
import json
import logging
import warnings
from datetime import timedelta
from pathlib import Path
from copy import deepcopy


import numpy as np
import tensorflow as tf
from tensorflow.keras.initializers import GlorotUniform  # GlorotNormal

from dataset import RadarData
from models import conv_net


# Parser
parser = argparse.ArgumentParser()
parser.add_argument('-run', default=0, help='num_run', type=int)

parser.add_argument('-train_day', default=0, help='day to train', type=int)
parser.add_argument('-test_day', default=0, help='day to test', type=int)
parser.add_argument('-experiment_name', default='test_experiment', help='' ,type=str)
parser.add_argument('-use_last_posterior', default=False, help='use the last posterior as prior', type=bool)

parser.add_argument('-num_clients', default=10, help="number of clients", type=int)
parser.add_argument('-num_examples', default=50, help="number of examples per device", type=int)

parser.add_argument('-sigma', default=1, help='sets sigma of prior', type=float)
parser.add_argument('-iterations', default=5, help="number of epochs", type=int)
parser.add_argument('-burn_in', default=2, help="burn-in period", type=int)

parser.add_argument('-lr', default=0.0001, help='sets the learning rate', type=float)
parser.add_argument('-batch_size', default=100, help='batch size', type=int)
args = parser.parse_args()
#print(args)

# Save metrics and losses
#SAVE_PATH = Path(f'results/bayesian-lr-{args.lr}-iter-{args.iterations}-num_clients-{args.num_clients}-sigma-{args.sigma}') / \
#                     args.experiment_name / f'run_{args.run}' / f'train_day_{args.train_day}-test_day_{args.test_day}'
SAVE_PATH = Path(f'results/bayesian-lr-{args.lr}-iter-{args.iterations}-num_clients-{args.num_clients}-sigma-{args.sigma}') / \
                     args.experiment_name / f'run_{args.run}'

os.makedirs(SAVE_PATH, exist_ok=True)


# Set up logger
LOG_FILE = SAVE_PATH  / "federated_training.log"
logging.basicConfig(
    filename=LOG_FILE,
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# Add logging to the console
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)  # Set the level for the console
console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(console_formatter)

# Suppress specific TensorFlow warnings or others if needed
warnings.filterwarnings("ignore", category=UserWarning)  # Suppresses warnings of category UserWarning
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow INFO and WARNING logs

logger = logging.getLogger()
logger.addHandler(console_handler)

logger.info("Arguments: %s", args)


tf.random.set_seed(1)
np.random.seed(1)

# GPU memory growth limitation
logger.info("GPUs Available: %s", tf.config.experimental.list_physical_devices('GPU'))
#print("GPUs Available: ", tf.config.experimental.list_physical_devices('GPU'))

# Get the name of the current conda environment
conda_env = os.environ.get("CONDA_DEFAULT_ENV")

# Print the name of the environment
#print(f"Current Conda Environment: {conda_env}")
logger.info("Current Conda Environment: %s", conda_env)

    

def load_priors(model, current_day, use_last_posterior=False):
    #print(use_last_posterior, )
    if use_last_posterior and current_day!=0:
        logger.info("Using the last day's posterior as prior")
        load_day = current_day - 1 # Previous training day

        #load_prior_path = SAVE_PATH.parent / f'train_day_{load_day}-test_day_{load_day}' / 'models' / 'prior'
        load_prior_path = SAVE_PATH / f'models_train_day_{load_day}/prior'
        model_mean = tf.keras.models.load_model(load_prior_path / 'model_mean.h5')
        #model_std = tf.keras.models.load_model(load_prior_path / 'model_std.h5')

        mu = [weight.numpy() for weight in model_mean.trainable_variables if 'normalization' not in weight.name]
        std = [tf.ones_like(weight.numpy()) * args.sigma for weight in model.trainable_variables if 'normalization' not in weight.name]
        #std = [weight.numpy() for weight in model_std.trainable_variables if 'normalization' not in weight.name]
        print('Using the last posterior as prior')

    else:
        #print('Using N(0, sigma**2) as prior')
        logger.info("Using N(0, sigma**2) as prior")

        mu = [tf.zeros_like(weight.numpy()) for weight in model.trainable_variables if 'normalization' not in weight.name]
        std = [tf.ones_like(weight.numpy()) * args.sigma for weight in model.trainable_variables if 'normalization' not in weight.name]

    return (mu, std)

def compute_prior(model):
    #model_files = [name for name in os.listdir(SAVE_PATH / 'models') 
    #               if ('std' not in name and 'mean' not in name) and name.endswith('.h5')]
    model_files = [name for name in os.listdir(SAVE_PATH / f'models_train_day_{args.train_day}')
                     if ('std' not in name and 'mean' not in name) and name.endswith('.h5')]


    # Store the mean and standard deviation for each weight
    architecture_mean = deepcopy(model) # Where you will save
    model_mean = [np.zeros_like(weight.numpy()) for weight in architecture_mean.trainable_variables 
                  if 'normalization' not in weight.name] # What you will save
    
    
    architecture_std = deepcopy(model) # Where you will save
    model_std = [np.zeros_like(weight.numpy()) for weight in architecture_std.trainable_variables 
                 if 'normalization' not in weight.name] # What you will save
    
    # Compute mean and standard deviation for each weight based on the saved models
    for model_file in model_files:
        #model = tf.keras.models.load_model(os.path.join(SAVE_PATH / 'models', model_file))
        model = tf.keras.models.load_model(SAVE_PATH / f'models_train_day_{args.train_day}/{model_file}')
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

    #architecture_mean.save(f'{SAVE_PATH}/models/prior/model_mean.h5')
    #architecture_std.save(f'{SAVE_PATH}/models/prior/model_std.h5')

    architecture_mean.save(SAVE_PATH / f'models_train_day_{args.train_day}/prior/model_mean.h5')
    architecture_std.save(SAVE_PATH / f'models_train_day_{args.train_day}/prior/model_std.h5')
    


def train_step(x, y, model, loss_fn, optimizer, train_acc_metric, prior, num_examples):
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss_value = loss_fn(y, logits) 
        loss_value *= tf.cast(num_examples, 'float32') # NOTE: Why is this here?
      
        loss_prior = 0.0
        cont = 0
        for weight in model.trainable_variables:
            if 'normalization' not in weight.name:
                loss_prior += 1/(2 * args.num_clients) * tf.reduce_sum(tf.square((weight - prior[0][cont]) / prior[1][cont]))
                cont += 1

        loss_value += loss_prior
        
    grads = tape.gradient(loss_value, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    
    # Move SGLD here
    c_weight = 0
    for num_weight, weight in enumerate(model.trainable_variables):
        if 'normalization' not in weight.name:
            model.trainable_variables[num_weight].assign_add(np.sqrt(2 * args.lr) * np.random.standard_normal(weight.shape))
            c_weight += 1

    train_acc_metric.update_state(y, logits)
    return loss_value, grads



def federated_process():

    assert args.num_clients > 0, 'Number of clients must be greater than 0'
    assert args.iterations > args.burn_in, 'Number of iterations must be greater than the burn-in period'
    

    # Specify Loss, Metrics and Optimizer
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)#from_logits=True)
    metric_train = tf.keras.metrics.SparseCategoricalAccuracy()

    # Create training datasets
    dataset = RadarData(args.num_clients, train_day=args.train_day)#, test_day=args.test_day) # TODO: ADD DAYS
    dataset.set_test_days(args.experiment_name, args.train_day) # exp1 -> 0, 1, 2; exp2 -> train_day; exp3 -> train_day

    assert args.num_clients * args.num_examples <= dataset.total_samples, 'Not enough samples for the number of devices and examples'
    dataset.split_train_data(args.num_examples, args.num_clients)
    
    # Create tf.Dataset for training and validation
    train_datasets = []
    for dev in range(args.num_clients):
        train_dataset = tf.data.Dataset.from_tensor_slices((dataset.devices_images[dev], dataset.devices_labels[dev]))
        train_dataset = train_dataset.shuffle(buffer_size=1000000, reshuffle_each_iteration=False
                                          ).batch(args.batch_size, drop_remainder=False)
        train_datasets.append(train_dataset)
    
    val_datasets = {}
    for day, data in dataset.test_days.items():
        val_dataset = tf.data.Dataset.from_tensor_slices((data[0], data[1]))
        val_dataset = val_dataset.batch(args.batch_size)
        val_datasets[day] = val_dataset

    #val_dataset = tf.data.Dataset.from_tensor_slices((dataset.x_val, dataset.y_val))
    #val_dataset = val_dataset.batch(args.batch_size)

    # Create models for devices and PS
    ps_model = conv_net(dev, input_size=dataset.input_size, num_outputs=dataset.num_classes)

    # Initialize model weight with normal distribution with a fixed seed
    initializer = GlorotUniform(seed=args.run)
    for weight in ps_model.trainable_variables:
        if 'normalization' not in weight.name:
            weight.assign(initializer(weight.shape))

    logger.info(f"Last weight: {weight[-1].numpy()}")

    device_models = []
    for dev in range(args.num_clients):
        # Initialize local models with PS model
        #model = deepcopy(ps_model)
        device_models.append(deepcopy(ps_model))

    device_models[0].summary()
    
    optimizers = []
    for dev in range(args.num_clients):
        optimizers.append(tf.keras.optimizers.SGD(learning_rate=args.lr))

    # Load priors
    prior = load_priors(ps_model, args.train_day, args.use_last_posterior) # Tuple with mu and std

    logger.info("Starting federated process...")
    for idx in range(args.iterations): # Epochs
        
        # Train each client for one epoch
        avg_loss, avg_acc = 0, 0
        cont_batch = 0
        for dev in range(args.num_clients):
            #avg_loss_client, avg_acc_client = 0, 0

            #num_batches = len(train_datasets[dev])
            for x_batch_train, y_batch_train in train_datasets[dev]: # Make several training steps (num_samples/batch_size)
                curr_loss, _ = train_step(x_batch_train, y_batch_train, device_models[dev], loss, optimizers[dev],
                                          metric_train, prior, args.num_examples)
            

                avg_loss += curr_loss.numpy()
                avg_acc += metric_train.result()
                cont_batch += 1

        avg_loss /= cont_batch
        avg_acc /= cont_batch
        """ avg_loss_client += curr_loss.numpy()
                avg_acc_client += metric_train.result()
            
            avg_loss_client /= num_batches
            avg_acc_client /= num_batches

            avg_loss += avg_loss_client
            avg_acc += avg_acc_client
        
        avg_loss /= args.num_clients
        avg_acc /= args.num_clients
        """
        
            
        # PS aggregation
        avg_model = [np.zeros_like(weight.numpy()) for weight in ps_model.trainable_variables if 'normalization' not in weight.name]
        for dev in range(args.num_clients):
            curr_params = [deepcopy(weight.numpy()) for weight in device_models[dev].trainable_variables if 'normalization' not in weight.name]

            cont = 0
            for id, weight in enumerate(ps_model.trainable_variables):
                if 'normalization' not in weight.name:
                    avg_model[cont] += deepcopy(curr_params[cont]) / args.num_clients
                    ps_model.trainable_variables[id].assign(deepcopy(avg_model[cont]))
                    cont += 1

        # PS sending model back
        for dev in range(args.num_clients):
            cont = 0
            for id, weight in enumerate(ps_model.trainable_variables):
                if 'normalization' not in weight.name:
                    device_models[dev].trainable_variables[id].assign(deepcopy(weight))
                    cont += 1

        logger.info(f"Iteration {idx + 1}/{args.iterations} - Loss: {avg_loss:.4f} - Accuracy: {avg_acc:.4f}")

        # Save models for ECE computation (all models after mini-batch)
        if idx > args.burn_in:
            
            os.makedirs(SAVE_PATH / 'softmax_outputs', exist_ok=True)
            os.makedirs(SAVE_PATH / f'models_train_day_{args.train_day}' / 'prior', exist_ok=True)
            

            for day, data in val_datasets.items():
                print('Test day:', day)

                logits = []
                labels = []
                # Save logitts for ECE computation
                #logits = np.zeros((len(data[1]), dataset.num_classes), dtype=np.float32)
                #labels = np.zeros((len(data[1]),), dtype=np.int32)
                
                #cont_data = 0
                for _, (x_val_batch, y_val_batch) in enumerate(val_dataset):
                    curr_logits = device_models[dev](x_val_batch, training=False).numpy()
                    logits.append(curr_logits)
                    labels.append(y_val_batch.numpy())
                    #logits[cont_data:cont_data+curr_logits.shape[0], :] = curr_logits
                    #labels[cont_data:cont_data+curr_logits.shape[0]] = y_val_batch.numpy()
                    #cont_data += curr_logits.shape[0]
                logits = np.concatenate(logits, axis=0)
                labels = np.concatenate(labels, axis=0)
                
                #logits = np.array(logits)
                #labels = np.array(labels)
                
                with open(SAVE_PATH / f'softmax_outputs/logits_{idx}_test_day_{day}.json', 'w') as f:
                    json.dump({'logits': logits.tolist(), 'labels': labels.tolist()}, f)

            # Save PS model
            # ps_model.save(SAVE_PATH / f'models/model_{idx}.h5')
            ps_model.save(SAVE_PATH / f'models_train_day_{args.train_day}/model_{idx}.h5')
            

    logger.info("Federated process finished")

    if args.use_last_posterior:
        logger.info(f"Computing prior for the next day ({args.train_day+1}) from the current posterior {args.train_day}...")
        compute_prior(ps_model)
        logger.info("Prior computed and saved")
    
    """
    model_files = [name for name in os.listdir(SAVE_PATH / 'models') 
                   if ('std' not in name and 'mean' not in name) and name.endswith('.h5')]
    
    # Store the mean and standard deviation for each weight
    architecture_mean = deepcopy(ps_model) # Where you will save
    model_mean = [np.zeros_like(weight.numpy()) for weight in architecture_mean.trainable_variables 
                  if 'normalization' not in weight.name] # What you will save
    
    
    architecture_std = deepcopy(ps_model) # Where you will save
    model_std = [np.zeros_like(weight.numpy()) for weight in architecture_std.trainable_variables 
                 if 'normalization' not in weight.name] # What you will save
    
    # Compute mean and standard deviation for each weight based on the saved models
    for model_file in model_files:
        model = tf.keras.models.load_model(os.path.join(SAVE_PATH / 'models', model_file))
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

    architecture_mean.save(f'{SAVE_PATH}/models/prior/model_mean.h5')
    architecture_std.save(f'{SAVE_PATH}/models/prior/model_std.h5')
    """
    
    

if __name__ == '__main__':
    start_time = time.time()
    federated_process()
    #print('Optimization finished in {} s'.format(time.time()-start_time))
    elapsed_time = timedelta(seconds=time.time() - start_time)
    logger.info(f"Optimization finished in {elapsed_time}")