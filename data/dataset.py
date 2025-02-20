import tensorflow as tf
import numpy as np
import scipy.io as sio
import os


class RadarData:
    def __init__(self, num_devices, train_day):#, test_day):
        
        train_data = sio.loadmat(os.path.join('data', 'radar', f'training_data_day_{train_day}.mat'))
        x_train = train_data['training_data'].reshape(-1, 256, 63, 1).astype('float32').clip(0) / 1000.0 # Normalize data to [0, 1]
        y_train = np.squeeze(train_data['training_labels'].astype('int32'))

        #test_data = sio.loadmat(os.path.join('data', 'radar', f'testing_data_day_{test_day}.mat'))
        #x_val = test_data['testing_data'].reshape(-1, 256, 63, 1).astype('float32').clip(0) / 1000.0
        #y_val = np.squeeze(test_data['testing_labels'].astype('int32'))
        
        self.input_size = (256, 63, 1)
        self.classes = np.unique(y_train)
        self.num_classes = len(self.classes)

        train_data, train_target = [], []
        for i in self.classes:
            indices_class = np.where(y_train == i)
            train_data.append(x_train[indices_class])
            train_target.append(y_train[indices_class])

        self.x_train = train_data
        self.y_train = train_target

        #self.x_val = x_val
        #self.y_val = y_val
        self.test_days = None

        self.num_devices = num_devices
        
        self.total_samples = x_train.shape[0]

        self.devices_images = []
        self.devices_labels = []


    def split_train_data(self, samples, num_devices):
        device_images = list()
        device_labels = list()

        for _ in range(num_devices):

            dev_images = np.zeros((samples, 256, 63, 1))
            dev_labels = np.zeros((samples,), dtype='int32')

            num_samples_per_class = int(samples / self.num_classes)
            for cls in self.classes:
                indices = np.arange(num_samples_per_class)

                selected_images = self.x_train[cls][indices, :, :]
                selected_labels = self.y_train[cls][indices]

                dev_images[cls * num_samples_per_class: (cls + 1) * num_samples_per_class, :, :] = selected_images
                dev_labels[cls * num_samples_per_class: (cls + 1) * num_samples_per_class] = selected_labels

                # Remove elements from numpy array (to avoid picking up same examples for different devices)
                self.x_train[cls] = np.delete(self.x_train[cls], indices, axis=0)
                self.y_train[cls] = np.delete(self.y_train[cls], indices)
            device_images.append(dev_images)
            device_labels.append(dev_labels)

        self.devices_images = device_images
        self.devices_labels = device_labels


    def set_test_days(self, experiment_name, train_day, num_test_examples):
        test_days = {}
    
        if experiment_name == 'exp1_train_d1':
            print('Setting all days as test days')
            
            for day in range(3):

                test_data = sio.loadmat(os.path.join('data', 'radar', f'testing_data_day_{day}.mat'))
                x_val = test_data['testing_data'].reshape(-1, 256, 63, 1).astype('float32').clip(0)[:num_test_examples] / 1000.0
                y_val = np.squeeze(test_data['testing_labels'].astype('int32'))[:num_test_examples]
                test_days[day] = (x_val, y_val)

        elif experiment_name == 'exp2_retrain_each_day' or experiment_name == 'exp3_retrain_each_day_with_prior':
            print('Setting test days as the same as train day')

            test_data = sio.loadmat(os.path.join('data', 'radar', f'testing_data_day_{train_day}.mat'))
            x_val = test_data['testing_data'].reshape(-1, 256, 63, 1).astype('float32').clip(0)[:num_test_examples] / 1000.0
            y_val = np.squeeze(test_data['testing_labels'].astype('int32'))[:num_test_examples]
            test_days[train_day] = (x_val, y_val)
        else:
            raise ValueError('Invalid experiment name')

        self.test_days = test_days