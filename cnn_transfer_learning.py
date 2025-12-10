import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix, accuracy_score
from keras.utils import to_categorical
from keras.models import Sequential, Model, load_model, model_from_json
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, Input
from keras.applications.vgg16 import VGG16
from keras.applications.vgg19 import VGG19
from keras.applications.inception_v3 import InceptionV3

# ----------------------------
# Paths and Variables
# ----------------------------
PATH = os.getcwd()
data_path = os.path.join(PATH, 'data')
data_dir_list = ['Di', 'Su']  # Make sure your local images are here
img_rows, img_cols, num_channel = 224, 224, 3
num_epoch = 2  # Adjust as needed
num_classes = len(data_dir_list)

# ----------------------------
# Load Images
# ----------------------------
img_data_list = []
classes_names_list = []

for dataset in data_dir_list:
    classes_names_list.append(dataset)
    print(f'Loading images from {dataset} folder')
    img_list = os.listdir(os.path.join(data_path, dataset))
    for img in img_list:
        input_img = cv2.imread(os.path.join(data_path, dataset, img))
        input_img_resize = cv2.resize(input_img, (img_rows, img_cols))
        img_data_list.append(input_img_resize)

# ----------------------------
# Preprocess Images
# ----------------------------
img_data = np.array(img_data_list).astype('float32') / 255
img_data = img_data.reshape(img_data.shape[0], img_data.shape[1], img_data.shape[2], num_channel)

num_of_samples = img_data.shape[0]
input_shape = img_data[0].shape

# Labels
classes = np.ones((num_of_samples,), dtype='int64')
classes[0:len(os.listdir(os.path.join(data_path, 'Di')))] = 0  # Di = 0
classes[len(os.listdir(os.path.join(data_path, 'Di'))):] = 1     # Su = 1
classes = to_categorical(classes, num_classes)

# Shuffle data
x, y = shuffle(img_data, classes, random_state=2)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=2)

# ----------------------------
# Custom CNN Model
# ----------------------------
def build_cnn(input_shape, num_classes):
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation='relu', input_shape=input_shape))
    model.add(Conv2D(32, (3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.5))
    
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.5))
    
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])
    return model

cnn_model = build_cnn(input_shape, num_classes)
cnn_model.summary()
cnn_hist = cnn_model.fit(X_train, y_train, batch_size=16, epochs=num_epoch,
                         validation_data=(X_test, y_test))

# Evaluate CNN
loss, accuracy = cnn_model.evaluate(X_test, y_test, batch_size=16)
print(f'[CNN] Test Loss: {loss}, Test Accuracy: {accuracy*100:.2f}%')

# ----------------------------
# Transfer Learning: VGG16
# ----------------------------
def transfer_learning_vgg16(X_train, y_train, X_test, y_test, num_classes, input_shape):
    image_input = Input(shape=input_shape)
    model = VGG16(input_tensor=image_input, include_top=True, weights='imagenet')
    
    last_layer = model.get_layer('fc2').output
    out = Dense(num_classes, activation='softmax', name='output')(last_layer)
    custom_model = Model(image_input, out)
    
    for layer in custom_model.layers[:-1]:
        layer.trainable = False
    
    custom_model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])
    hist = custom_model.fit(X_train, y_train, batch_size=10, epochs=num_epoch, verbose=1,
                            validation_data=(X_test, y_test))
    loss, accuracy = custom_model.evaluate(X_test, y_test, batch_size=10)
    print(f'[VGG16] Test Loss: {loss}, Test Accuracy: {accuracy*100:.2f}%')
    return custom_model

vgg16_model = transfer_learning_vgg16(X_train, y_train, X_test, y_test, num_classes, input_shape)

# ----------------------------
# Save Predictions
# ----------------------------
y_pred = np.argmax(vgg16_model.predict(X_test), axis=1)
predictions_df = pd.DataFrame({
    'Actual': np.argmax(y_test, axis=1),
    'Predicted': y_pred,
    'Predicted_Name': np.where(y_pred==0,"Di","Su")
})
os.makedirs('outputs', exist_ok=True)
predictions_df.to_csv('outputs/predictions.csv', index=False)

# ----------------------------
# Save Model
# ----------------------------
os.makedirs('models', exist_ok=True)
vgg16_model.save('models/vgg16_model.hdf5')
