from calendar import c
from turtle import color
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import json
import os
import numpy as np


#import matplotlib
#matplotlib.rc('xtick', labelsize=10) 
#matplotlib.rc('ytick', labelsize=10)

# Plot reliability diagram
def plot_reliability_diagram(probabilities, true_labels, name='reliability_diagram.png'):
    
    
    confidence = np.max(probabilities, axis=1)  # Probability of the predicted class
    
    # Define confidence bins
    bins = np.linspace(0, 1, 11)  # 10 bins (0-0.1, 0.1-0.2, ..., 0.9-1.0)
    
    bin_midpoints = (bins[:-1] + bins[1:]) / 2
    bin_indices = np.digitize(confidence, bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(bins) - 2) # NEW
    
    # Compute accuracy, average confidence and number of samples per bin 
    bin_acc, bin_conf, bin_samples = [], [], []
    total_samples = len(true_labels)
    
    ece = 0.0
    for i in range(len(bins) - 1):
        print('Bin:', i)
        
        bin_mask = (bin_indices == i)
        print(sum(bin_mask))
        if np.sum(bin_mask) > 0:
            y = true_labels[bin_mask]
            y_hat = np.argmax(probabilities[bin_mask], axis=1)
            acc = sum(y_hat == y)/len(y)
            print('Accuracy:', acc)
            
            conf = sum(confidence[bin_mask]) / len(y)
            print('Confidence:', conf)

            bin_acc.append(acc)
            bin_conf.append(conf)

            num_samples = np.sum(bin_mask)
            samples = num_samples/total_samples
            print('Samples', num_samples)
            print('Samples (fraction):', samples)
            bin_samples.append(samples)

            ece += (num_samples/total_samples) * np.abs(acc - conf) 

        else:
            # Remove the first bin
            bin_midpoints = bin_midpoints[1:]
            
    print(sum(bin_samples))
    mean_acc = sum(probabilities.argmax(axis=1) == true_labels) / len(true_labels)
    print('Mean Accuracy:', mean_acc)

    # Plot reliability diagram
    bar_width = 0.09
    #plt.figure(figsize=(18, 10))
    plt.figure(figsize=(3.54,3.54), dpi=600)
    #plt.bar(bin_midpoints, bin_conf, width=bar_width, label="Mean Confidence", edgecolor='black', alpha=0.7)
    #plt.bar(bin_midpoints, bin_acc, width=bar_width, label="Accuracy", edgecolor='black', alpha=0.5) # aka 'Outputs'
    
    plt.bar(bin_midpoints, 
            bin_conf, 
            width=bar_width, 
            label="Outputs", 
            edgecolor='black', 
            alpha=0.7, 
            color='blue'
    )
    #plt.bar(bin_midpoints, bin_acc, width=bar_width, label="Accuracy", edgecolor='black', alpha=0.5) # aka 'Outputs'
    

    # Add filled part for overconfident and underconfident predictions (bars)

    # Bars for differences (highlight over/underconfidence)
    diff = np.array(bin_acc) - np.array(bin_conf)

    under_confident = np.maximum(diff, 0)  # Positive differences
    over_confident = np.minimum(diff, 0)  # Negative differences

    #plt.bar(bin_midpoints, over_confident, width=bar_width, label="Overconfident", alpha=0.2, color='red', edgecolor='black', bottom=bin_conf, hatch='//')
    #plt.bar(bin_midpoints, under_confident, width=bar_width, label="Underconfident", alpha=0.2, color='green', edgecolor='black', bottom=bin_conf, hatch='\\\\')

    plt.bar(bin_midpoints, 
            under_confident+over_confident, 
            width=bar_width, 
            alpha=0.3, 
            color='red', 
            edgecolor='red',
            linewidth=2,
            bottom=bin_conf, hatch='//',
            label="Gap"
    )
    

    print(bin_midpoints)
    plt.plot([bin_midpoints[0] - bar_width/2, 1], 
             [bin_midpoints[0] - bar_width/2, 1], 
             'k--', 
             #label="Perfectly calibrated", 
             alpha=0.3
    )
    
    plt.xlabel("Confidence", fontsize=10)
    plt.ylabel("Accuracy", fontsize=10)
    plt.title("Reliability Diagram", fontsize=12)
    #plt.xlim(bin_midpoints[0]-0.05, 1) # If we want to ignore the first empty bins
    plt.xlim(0.1, 1)
    plt.ylim(0, 1)
    
    # Adding legend
    legend = plt.legend(loc='upper left') 
    # Get the location of the legend
    legend_bbox = legend.get_window_extent(renderer=plt.gcf().canvas.get_renderer())
    legend_bbox_in_data_coords = plt.gca().transData.inverted().transform(legend_bbox)

    text_x = legend_bbox_in_data_coords[0][0] # Left edge of the legend
    text_y = legend_bbox_in_data_coords[0][1] - 0.01  # Slightly below the legend
    
    # Add ECE and Avg Accuracy as text under the legend position
    plt.text(text_x, 
             text_y, 
             f"ECE: {ece:.2f}\nAvg acc: {mean_acc:.2f}", 
            fontsize=10, 
            verticalalignment='top'
    )
    
    plt.grid()
    plt.savefig(name, bbox_inches='tight')
    #plt.show()


# Plot reliability diagram
def plot_confidence_histogram(probabilities, true_labels, name='reliability_diagram.png'):
    
    confidence = np.max(probabilities, axis=1)  # Probability of the predicted class
    
    # Define confidence bins
    bins = np.linspace(0, 1, 11)  # 10 bins (0-0.1, 0.1-0.2, ..., 0.9-1.0)
    bin_midpoints = (bins[:-1] + bins[1:]) / 2
    bin_indices = np.digitize(confidence, bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(bins) - 2) # NEW

    # Compute accuracy, average confidence and number of samples per bin 
    bin_acc, bin_conf, bin_samples = [], [], []
    total_samples = len(true_labels)
    
    for i in range(len(bins) - 1):
        print('Bin:', i)
        
        bin_mask = (bin_indices == i)
        print(sum(bin_mask))
        if np.sum(bin_mask) > 0:
            y = true_labels[bin_mask]
            y_hat = np.argmax(probabilities[bin_mask], axis=1)
            acc = sum(y_hat == y)/len(y)
            print('Accuracy:', acc)
            
            conf = sum(confidence[bin_mask]) / len(y)
            print('Confidence:', conf)

            bin_acc.append(acc)
            bin_conf.append(conf)

            num_samples = np.sum(bin_mask)
            samples = num_samples/total_samples
            print('Samples', num_samples)
            print('Samples (fraction):', samples)
            bin_samples.append(samples)
        else:
            # Remove the first bin
            bin_midpoints = bin_midpoints[1:]
            
    print(sum(bin_samples))
    mean_acc = sum(probabilities.argmax(axis=1) == true_labels) / len(true_labels)
    mean_conf = np.mean(confidence)
    print('Mean Accuracy:', mean_acc)
    print('Mean Confidence:', mean_conf)

    # Plot confidence histogram
    bar_width = 0.09
    plt.figure(figsize=(3.54,3.54), dpi=600)
    plt.bar(bin_midpoints, 
            bin_samples, 
            width=bar_width, 
            label="Relative Amount of Samples", 
            edgecolor='black',
            alpha=0.7,
            color='blue'
    )




    # Add mean confidence as a line
    plt.axvline(x=mean_conf, color='blue', linestyle='--')#, label="Mean Confidence")
    # Add text with the mean confidence
    plt.text(mean_conf, 0.5, "Avg. confidence", color='blue', fontsize=12, rotation=90, verticalalignment='center')
    
    plt.axvline(x=mean_acc, color='red', linestyle='--')#, label="Mean Accuracy")
    # Add text with the mean confidence
    plt.text(mean_acc, 0.5, "Accuracy", color='red', fontsize=12, rotation=90, verticalalignment='center')
    

    plt.xlabel("Confidence", fontsize=10)
    plt.ylabel("% of Samples", fontsize=10)
    plt.title("Confidence Histogram", fontsize=12)
    #plt.xlim(bin_midpoints[0]-0.05, 1)# If we want to ignore the first empty bins
    plt.xlim(0.1, 1)
    plt.ylim(0, 1)
    #plt.legend(loc='upper left') 
    
    plt.grid()
    plt.savefig(name, bbox_inches='tight')
    #plt.show()



# Set parameters for the folder
run_ = 0
lr_ = 0.0001
iter_ = 100
burn_in_ = 40
num_clients_ = 10
sigma_ = 1.0

base_path = "/mnt/c/Users/useva/MyFiles/Projects/bayesian-fl/results/"
template = "bayesian-lr-{}-iter-{}-burn_in-{}-num_clients-{}-sigma-{}/"

experiment_names = ['exp1_train_d1/', 
                    'exp2_retrain_each_day/', 
                    'exp3_retrain_each_day_with_prior/']

# Which experiment to use
experiment = experiment_names[2]


# Load all json files
path = base_path + template.format(lr_, iter_, burn_in_, num_clients_, sigma_) +\
      experiment + f'run_{run_}/' + 'softmax_outputs/'

if __name__ == '__main__':

    print(experiment)
    # Load all json files
    file_names = os.listdir(path)

    file_names.sort()
    
    file_groups = defaultdict(list)
    for file_name in file_names:
        # Extract the ID and day using the naming convention (e.g., 'logits_101_test_day_0')
        id_part = "_".join(file_name.split("_")[:2])  # e.g., 'logits_101'
        file_groups[id_part].append(file_name)


    # Loop over files to get logits and labels
    logits = []
    labels = []

    
    for id_part, files in file_groups.items():
        # Sort the files by day (assuming 'day_0', 'day_1', ... in the file names)
        files_sorted = sorted(files, key=lambda x: int(x.split('_')[-1].split('.')[0]))

        # Ensure we process groups of 3 files
        for i in range(0, len(files_sorted), 3):
            group = files_sorted[i:i+3]
            if len(group) < 3:
                print(f"Skipping incomplete group: {group}")
                continue  # Skip incomplete groups

            # Step 4: Concatenate logits
            concatenated_logits = []
            concatenated_labels = []
            for file_name in group:
                with open(f"{path}/{file_name}", 'r') as f:
                    data = json.load(f)
                    concatenated_logits.append(data['logits'])
                    concatenated_labels.append(data['labels'])

            # Combine into a single array of shape (d1+d2+d3, 10)
            concatenated_logits = np.vstack(concatenated_logits)
            concatenated_labels = np.hstack(concatenated_labels)
            logits.append(concatenated_logits)
            labels.append(concatenated_labels)



    # Convert to numpy arrays
    logits = np.array(logits) # (num_samples_from_SGLD, num_examples, num_classes)
    labels = np.array(labels) # (num_samples_from_SGLD, num_examples)
    print(logits.shape, labels.shape)

    # Apply softmax to logits
    probabilities = tf.nn.softmax(logits, axis=2).numpy()

    mean_logits = np.mean(probabilities, axis=0) # (num_examples, num_classes)

    # Plot reliability diagram
    save_path = base_path + template.format(lr_, iter_, burn_in_, num_clients_, sigma_) + experiment + f'run_{run_}/' 

    plot_reliability_diagram(mean_logits, labels[0], name=save_path + f'reliability_diagram_{experiment[:-1]}.png')
    plot_confidence_histogram(mean_logits, labels[0], name=save_path + f'confidence_histogram_{experiment[:-1]}.png')