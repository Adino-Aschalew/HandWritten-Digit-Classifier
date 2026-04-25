from matplotlib import pyplot as plt
import numpy as np

def visualize_predictions(predcs, x_test, y_test, num_images=100, start_index=0):
    
    plt.figure(figsize=(15,15))
    
    for i in range(num_images):
        plt.subplot(10, 10, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        
        
        pred = np.argmax(predcs[start_index + i])
        gt = y_test[start_index + i]
        
        col = 'blue' if pred == gt else 'red'
        plt.imshow(x_test[start_index + i], cmap=plt.cm.binary)
        plt.xlabel('i={}, pred={}, gt={}'.format(start_index + i, pred, gt), color=col, fontsize=8)
        plt.title(f"Pred: {pred}", color=col, fontsize=9)
        
    plt.tight_layout()
    plt.show()
        
def plot_predictions_distribution(predcs, index):
            plt.figure(figsize=(6,3))
            plt.bar(range(10), predcs[index], color='blue')
            plt.xticks(range(10))
            plt.xlabel('Digit')
            plt.ylabel('Probability')
            plt.plot(predcs[index], marker='o', color='red')
            plt.title(f'Prediction Distribution for Image {index}')
            plt.show()
            