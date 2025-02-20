import os
import requests
import gdown
import zipfile

import numpy as np
import scipy.io as sio


DAYS = range(0, 3) # 3 days
DEVICES = range(1, 10) # 9 classes

BASE_PATH = 'data/'
DATA_PATH = BASE_PATH + 'raw'
SAVE_PATH = BASE_PATH + 'radar'
GDRIVE_LINK = "https://drive.google.com/file/d/1749tJQ7q73TtOz0SSKEG6qwVI-QGFs6h/view?usp=sharing"
#"https://drive.google.com/file/d/1749tJQ7q73TtOz0SSKEG6qwVI-QGFs6h/view?usp=drive_link"



def download_and_unzip_gdrive(gdrive_link, output_dir):
    # Extract the file ID from the Google Drive link
    file_id = gdrive_link.split('/')[-2]
    download_url = f"https://drive.google.com/uc?id={file_id}"

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Path to save the downloaded zip file
    zip_path = os.path.join(output_dir, "raw.zip")
    
    if not os.path.exists(zip_path):
        # Download the file
        gdown.download(download_url, zip_path, quiet=False)
        
    # Unzip the file
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)
    
    # Remove the zip file
    os.remove(zip_path)
    print(f"Contents extracted to: {output_dir}")

def prepare_train():
    for day in DAYS:

        # Swap day 1 and day 2
        if day == 1:
            day = 2
        elif day == 2:
            day = 1
        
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
        # Swap day 1 and day 2
        if day == 1:
            day = 2
        elif day == 2:
            day = 1
            
        file_path = os.path.join(DATA_PATH, f'test_data_range_azimuth_day{day}', f'mmwave_data_test.mat')
        test_data = sio.loadmat(file_path)

        x, y = test_data[f'mmwave_data_test'], test_data[f'label_test']
            
        print(f'Day {day} data')
        print(f'x shape: {x.shape}')
        print(f'y shape: {y.shape}')

        # Save data
        sio.savemat(f'{SAVE_PATH}/testing_data_day_{day}.mat', {'testing_data': x, 'testing_labels': y})


if __name__ == '__main__':
    if not os.path.exists(DATA_PATH):
        print('Downloading raw data')
        # Download the data
        download_and_unzip_gdrive(GDRIVE_LINK, BASE_PATH)
    else:
        print('Raw data already exists')

    if not os.path.exists(SAVE_PATH):
        os.makedirs(SAVE_PATH)    
    
    # Prepare train data by merging the device for each day
    print('Prepare train data')
    if not os.path.exists(SAVE_PATH):
        os.makedirs(SAVE_PATH)
    prepare_train()
    
    # Prepare test data by renaming the file
    print('Prepare test data')
    prepare_test()
