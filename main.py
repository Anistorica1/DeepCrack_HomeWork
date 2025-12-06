# -*- coding : utf-8 -*-
"""
Author:Anistorica
Date:2/18/2025
Description:DeepCrack model train+test
version:1.1
"""


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers , models
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split

def preprocess(image_path,mask_path,target_size=(256,256)):
    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path,cv2.IMREAD_GRAYSCALE)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换图像格式
    image_resized = cv2.resize(image,target_size)
    image_blurred = cv2.GaussianBlur(image_resized,(5,5),0)  # 高斯
    mask_resized = cv2.resize(mask,target_size)
    image_normalized = image_blurred/255.0
    mask_binary = np.where(mask_resized > 127, 1, 0).astype(np.float32)
    mask_binary = np.expand_dims(mask_binary, axis=-1)
    return image_normalized, mask_binary

def mismatch(y_true, y_pred):
    mark = 0
    y_true_binary = (y_true > 0.5).astype(np.float32)
    y_pred_binary = (y_pred > 0.5).astype(np.float32)
    diff = np.abs(y_true_binary - y_pred_binary)  # abs是绝对值,这里返回的是数组
    mismatch_indices = np.where(diff > 0.5)
    if len(mismatch_indices[0]) > 3000:
        mark = 1
    return mark

def unet_model(input_size = (256,256,3)):
    inputs = layers.Input(input_size)
    c1 = layers.Conv2D(32,(3,3),activation='relu',padding='same')(inputs)
    c1 = layers.Conv2D(32,(3,3),activation='relu',padding='same')(c1)
    p1 = layers.MaxPooling2D(pool_size=(2,2))(c1)

    c2 = layers.Conv2D(64,(3,3),activation='relu',padding='same')(p1)
    c2 = layers.Conv2D(64,(3,3),activation='relu',padding='same')(c2)
    p2 = layers.MaxPooling2D(pool_size=(2,2))(c2)

    c3 = layers.Conv2D(128,(3,3),activation='relu',padding='same')(p2)
    c3 = layers.Conv2D(128,(3,3),activation='relu',padding='same')(c3)
    p3 = layers.MaxPooling2D(pool_size=(2,2))(c3)

    u1 = layers.UpSampling2D((2,2))(p3)
    u1 = layers.Conv2D(64,(3,3),activation='relu',padding='same')(u1)
    u1 = layers.Conv2D(64,(3,3),activation='relu',padding='same')(u1)

    u2 = layers.UpSampling2D((2,2))(u1)
    u2 = layers.Conv2D(32,(3,3),activation='relu',padding='same')(u2)
    u2 = layers.Conv2D(32,(3,3),activation='relu',padding='same')(u2)

    u3 = layers.UpSampling2D((2,2))(u2)
    u3 = layers.Conv2D(16,(3,3),activation='relu',padding='same')(u3)
    u3 = layers.Conv2D(16,(3,3),activation='relu',padding='same')(u3)

    outputs = layers.Conv2D(1,(3,3),activation='sigmoid',padding='same')(u3)
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    return model

train_img_path = r'E:\py\DeepCrack\Crack_Data\DeepCrack\train_img'
train_lab_path = r'E:\py\DeepCrack\Crack_Data\DeepCrack\train_lab'
test_img_path = r'E:\py\DeepCrack\Crack_Data\DeepCrack\test_img'
test_lab_path = r'E:\py\DeepCrack\Crack_Data\DeepCrack\test_lab'
image_files = os.listdir(train_img_path)
mask_files = os.listdir(train_lab_path)
test_files = os.listdir(test_img_path)
test_mask_files = os.listdir(test_lab_path)

images = []
masks = []
for i in range(len(image_files)):
    img_path = os.path.join(train_img_path, image_files[i])
    mask_path = os.path.join(train_lab_path, mask_files[i])
    img,mask = preprocess(img_path,mask_path,target_size=(256,256))
    images.append(img)
    masks.append(mask)
images = np.array(images)
masks = np.array(masks)
x_train, x_test, y_train, y_test = train_test_split(images,masks,test_size=0.2)

test_images = []
test_masks = []
for i in range(len(test_files)):
    img_path = os.path.join(test_img_path, test_files[i])
    mask_path = os.path.join(test_lab_path, test_mask_files[i])
    img,mask = preprocess(img_path,mask_path,target_size=(256,256))
    test_images.append(img)
    test_masks.append(mask)
test_images = np.array(test_images)
test_masks = np.array(test_masks)
if os.path.exists('unet.h5'):
    model = load_model('unet.h5')
    print('model loaded')
else:
    model = unet_model()
    history = model.fit(x_train,y_train,validation_data=(x_test,y_test),epochs=10,batch_size = 8)
    loss, accuracy = model.evaluate(x_test,y_test)
    print(f'Loss: {loss}, Accuracy: {accuracy}')
    model.save('unet.h5')

predictions = (model.predict(x_test) > 0.1).astype(np.float32)
check = 0
for i in range(0,len(x_test)):

    if (mismatch(y_test[i],predictions[i])):
        plt.subplot(1,3,1)
        plt.imshow(x_test[i])
        plt.title('Origin')
        plt.axis('off')

        plt.subplot(1,3,2)
        plt.imshow(predictions[i],cmap='gray')
        plt.title('Prediction')
        plt.axis('off')

        plt.subplot(1,3,3)
        plt.imshow(y_test[i])
        plt.title('Ground Truth')
        plt.axis('off')

        plt.show()
        check = 1
if (check == 0):
    print("Not Found")
