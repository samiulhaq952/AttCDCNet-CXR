import os
import random
from glob import glob

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from keras import initializers

import matplotlib.pyplot as plt
import numpy as np
import splitfolders

from IPython.display import display
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications.densenet import (DenseNet121, preprocess_input)
from tensorflow.keras.callbacks import LearningRateScheduler, Callback, ModelCheckpoint
from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout, Flatten, Input)
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow.keras.backend as K




# Print the subdirectories of the dataset
DATASET_PATH = 'covid-19_radiography_dataset'
dir_list = os.listdir(DATASET_PATH)
print(dir_list)

# Print the number of images per subdirectory
num_of_images = []
for root, dirs, files in os.walk(DATASET_PATH):
    if root == DATASET_PATH: continue
    print('{}: {}'.format(os.path.basename(root), len(files)))
    num_of_images.append(len(files))

# Display a random image and print its path, size, mode, and format
SEED = 123
random.seed(SEED)
rand_img = Image.open(random.choice(glob(DATASET_PATH + '/**/*')))

print('path:', rand_img.filename)
print('size:', rand_img.size)
print('mode:', rand_img.mode)
print('format:', rand_img.format)
display(rand_img)

# Plot the number of images per subdirectory
x_coord = np.arange(len(dir_list))
colors = ['#f4b183', '#9dc3e6', '#a9d18e', '#ffd966']

fig, ax = plt.subplots(facecolor='white', figsize=(6, 6))
ax.bar(x_coord, num_of_images, color=colors)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_color('#EEEEEE')

ax.yaxis.grid(True, color='#EEEEEE')
ax.set_axisbelow(True)

plt.xticks(x_coord, dir_list)
ax.tick_params(bottom=False, left=False)

plt.title('Number of CXR Images Per Category', fontweight='bold')
plt.ylabel('Number of CXR Images')

for i in range(len(x_coord)):
    plt.text(i, num_of_images[i], num_of_images[i], ha='center')

plt.tight_layout()
plt.savefig('figures/bar_chart.png', dpi=200)
plt.show()

# Plot the percent distribution of images across subdirectories
plt.figure(facecolor='white', figsize=(6, 6))
plt.pie(num_of_images,
        labels=dir_list,
        colors=colors,
        autopct='%.1f%%',
        startangle=90)
plt.title('Percent Distribution of CXR Images Across Categories', fontweight='bold')
plt.savefig('figures/pie_chart.png', dpi=200)
plt.show()

# Display random images, one from each category
plt.figure(facecolor='white', figsize=(12, 3))
for i in range(4):
    ax = plt.subplot(1, 4, i + 1)
    path = random.choice(glob(DATASET_PATH + '/' + dir_list[i] + '/*'))
    plt.imshow(Image.open(path), cmap='gray')
    plt.title(dir_list[i])
    plt.axis('off')
plt.savefig('figures/random_images.png', dpi=200)
plt.show()

# Split the dataset folder into test, train, and val folders
OUTPUT_PATH = 'dataset_subsets'
if not os.path.exists(OUTPUT_PATH):
    splitfolders.ratio(DATASET_PATH, OUTPUT_PATH, SEED, (.7, .1, .2))

# Initialize the flow_from_directory args
IMG_DIMS = 224
TARGET_SIZE = (IMG_DIMS, IMG_DIMS)
COLOR_MODE = 'rgb'
CLASS_MODE = 'categorical'
BATCH_SIZE = 64

# Take the path to the train folder and generate batches of data
TRAIN_PATH = os.path.join(OUTPUT_PATH, 'train')
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=5,
    width_shift_range=0.05,
    height_shift_range=0.05,
    brightness_range=[0.9, 1.1],
    zoom_range=[0.9, 1.1],
    horizontal_flip=True)
train_gen = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=TARGET_SIZE,
    color_mode=COLOR_MODE,
    class_mode=CLASS_MODE,
    batch_size=BATCH_SIZE,
    seed=SEED)

# Take the path to the val folder and generate batches of data
VAL_PATH = os.path.join(OUTPUT_PATH, 'val')
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
val_gen = val_datagen.flow_from_directory(
    VAL_PATH,
    target_size=TARGET_SIZE,
    color_mode=COLOR_MODE,
    class_mode=CLASS_MODE,
    batch_size=BATCH_SIZE,
    seed=SEED)

# Take the path to the test folder and generate batches of data
TEST_PATH = os.path.join(OUTPUT_PATH, 'test')
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_gen = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=TARGET_SIZE,
    color_mode=COLOR_MODE,
    class_mode=CLASS_MODE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=SEED)

# Print the paths to the directories to read images from
print(train_gen.directory)
print(val_gen.directory)
print(test_gen.directory)

# Print the dictionary that maps class names to class indices
print(train_gen.class_indices)

# Print the shapes of the first training batch tuple
images, labels = next(iter(train_gen))
print('images shape:', images.shape)  # (batch_size, *target_size, channels)
print('labels shape:', labels.shape)  # (batch_size, num_classes)

# Enhanced DenseNet121 with attention and depthwise separable convolutions
def conv_block(x, growth_rate):
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(growth_rate * 4, (1, 1), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.DepthwiseConv2D((3, 3), padding='same')(x)
    x = layers.Conv2D(growth_rate, (1, 1), padding='same')(x)
    return x

def dense_block(x, growth_rate, num_layers):
    for _ in range(num_layers):
        conv = conv_block(x, growth_rate)
        x = layers.Concatenate()([x, conv])
    return x

def transition_block(x, compression_factor):
    num_channels = int(x.shape[-1])
    num_channels = int(num_channels * compression_factor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(num_channels, (1, 1), padding='same')(x)
    x = layers.AveragePooling2D((2, 2), strides=(2, 2))(x)
    return x

def attention_block(x):
    num_channels = int(x.shape[-1])
    attention = layers.GlobalAveragePooling2D()(x)
    attention = layers.Dense(num_channels // 4, activation='relu')(attention)
    attention = layers.Dense(num_channels, activation='sigmoid')(attention)
    attention = layers.Reshape((1, 1, num_channels))(attention)
    x = layers.Multiply()([x, attention])
    return x

def build_enhanced_densenet121(input_shape, num_classes):
    input = layers.Input(shape=input_shape)
    x = layers.Conv2D(64, (7, 7), strides=(2, 2), padding='same')(input)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

def focal_loss(gamma=2., alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        """
        Focal loss for multi-class classification.
        Arguments:
        y_true -- true labels, one-hot encoded.
        y_pred -- predicted labels, softmax outputs.
        gamma -- focusing parameter.
        alpha -- balancing factor.
        """
        y_true = K.cast(y_true, dtype='float32')
        y_pred = K.cast(y_pred, dtype='float32')
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1. - epsilon)
        
        cross_entropy = -y_true * K.log(y_pred)
        loss = alpha * K.pow(1 - y_pred, gamma) * cross_entropy
        return K.sum(loss, axis=-1)
    
    return focal_loss_fixed

    # Dense Blocks
    for num_layers in [6, 12, 24, 16]:
        x = dense_block(x, 32, num_layers)
        x = attention_block(x)  # Adding attention mechanism after each dense block
        if num_layers != 16:
            x = transition_block(x, 0.5)  # Adding transition block between dense blocks

    x = layers.GlobalAveragePooling2D()(x)
    output = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(input, output)
    return model

# Define hyperparameters
EPOCHS = 20
ETA = 0.0001

# Select metrics
METRICS = ['categorical_accuracy', Precision(), Recall()]

# Define the filepath format for saving the weights
checkpoint_filepath = './checkpoints/weights_epoch_{epoch:02d}.weights.h5'

# Create a ModelCheckpoint callback to save weights every Nth epoch
save_weights_callback = ModelCheckpoint(
    filepath=checkpoint_filepath,
    save_weights_only=True,
    save_freq='epoch'  # Save weights every epoch
)

# Define focal loss with the desired parameters
loss_function = focal_loss(gamma=2.0, alpha=0.25)

# Build and compile the enhanced DenseNet121 model
input_shape = (IMG_DIMS, IMG_DIMS, 3)
num_classes = 4
enhanced_model = build_enhanced_densenet121(input_shape, num_classes)
enhanced_model.compile(optimizer='adam', loss=loss_function, metrics=METRICS)

# Create a learning rate scheduler callback
def scheduler(epoch):
    if epoch > 10:
        return ETA * 0.1
    else:
        return ETA
callback = LearningRateScheduler(scheduler)

# Estimate class weights for the unbalanced dataset
cls_wt = compute_class_weight(class_weight='balanced',
                              classes=np.unique(train_gen.labels),
                              y=train_gen.labels)
class_weight = {0: cls_wt[0], 1: cls_wt[1], 2: cls_wt[2], 3: cls_wt[3]}
print(class_weight)

# Train the model
history = enhanced_model.fit(train_gen,
                             epochs=EPOCHS,
                             callbacks=[callback, save_weights_callback],
                             validation_data=val_gen,
                             class_weight=class_weight)

def plot_metric_history(metric, val_metric, y_label, title):
    """
    Plots a training history metric.

    :param metric: the metric key
    :param val_metric: the validation metric key
    :param y_label: the y-axis label
    :param title: the title
    :return: None
    """
    plt.figure(facecolor='white', figsize=(8, 6))
    plt.plot(history.history[metric])
    plt.plot(history.history[val_metric])
    plt.ylabel(y_label)
    plt.xlabel('epoch')
    plt.title(title)
    plt.legend(['training', 'validation'])
    plt.savefig('figures/' + y_label + '.png', dpi=200)
    plt.show()

# Visualize loss history
plot_metric_history(metric='loss',
                    val_metric='val_loss',
                    y_label='focal loss',
                    title='Loss')

# Visualize accuracy history
plot_metric_history(metric='categorical_accuracy',
                    val_metric='val_categorical_accuracy',
                    y_label='categorical accuracy',
                    title='Accuracy')

# Visualize precision history
plot_metric_history(metric='precision',
                    val_metric='val_precision',
                    y_label='precision',
                    title='Precision')

# Visualize recall history
plot_metric_history(metric='recall',
                    val_metric='val_recall',
                    y_label='recall',
                    title='Recall')

# Evaluate the customized DenseNet121 model
result = enhanced_model.evaluate(test_gen)
print(dict(zip(enhanced_model.metrics_names, result)))

# Generate output predictions for the test input samples
predictions = enhanced_model.predict(test_gen)

# Initialize true and predicted label values
y_true = test_gen.labels
y_pred = np.argmax(predictions, axis=1)

# Build a text report showing the main classification metrics
report = classification_report(y_true, y_pred)
print(report)

# Plot a confusion matrix given true and predicted labels
fig, ax = plt.subplots(facecolor='white', figsize=(12, 8), dpi=75)
fig = ConfusionMatrixDisplay.from_predictions(y_true,
                                              y_pred,
                                              display_labels=test_gen.class_indices,
                                              include_values=True,
                                              normalize='pred',
                                              values_format='.2f',
                                              cmap='viridis',
                                              ax=ax)
plt.tick_params(left=False, bottom=False)
plt.title('Confusion Matrix', fontsize=15, fontweight='bold', pad=30)
plt.savefig('figures/confusion_matrix.png', dpi=200)
plt.show()


