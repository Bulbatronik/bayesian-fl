import os
import numpy as np
import scipy.io as sio


DAYS = range(0, 3) # 3 days
DEVICES = range(1, 10) # 9 classes
DATA_PATH = 'data/raw'
SAVE_PATH = 'data/radar'


def prepare_train():
    for day in DAYS:
        x = []
        y = []

        for device in DEVICES:
            file_path = os.path.join(DATA_PATH, f'training_data_range_azimuth_day{day}', f'mmwave_data_train_{device}.mat')
            train_data = sio.loadmat(file_path)

            x.append(train_data[f'mmwave_data_train_{device}'])
            y.append(train_data[f'label_train_{device}'])
            
        x = np.concatenate(x, axis=0)
        y = np.concatenate(y, axis=0)

        print(f'Day {day} data')
        print(f'x shape: {x.shape}')
        print(f'y shape: {y.shape}')

        # Save data
        sio.savemat(f'{SAVE_PATH}/training_data_day_{day}.mat', {'training_data': x, 'training_labels': y})


def prepare_test():
    for day in DAYS:
        file_path = os.path.join(DATA_PATH, f'test_data_range_azimuth_day{day}', f'mmwave_data_test.mat')
        test_data = sio.loadmat(file_path)

        x, y = test_data[f'mmwave_data_test'], test_data[f'label_test']
            
        print(f'Day {day} data')
        print(f'x shape: {x.shape}')
        print(f'y shape: {y.shape}')

        # Save data
        sio.savemat(f'{SAVE_PATH}/testing_data_day_{day}.mat', {'testing_data': x, 'testing_labels': y})


if __name__ == '__main__':
    if not os.path.exists(SAVE_PATH):
        os.makedirs(SAVE_PATH)    
    
    # Prepare train data by merging the device for each day
    print('Prepare train data')
    prepare_train()
    
    # Prepare test data by renaming the file
    print('Prepare test data')
    prepare_test()
