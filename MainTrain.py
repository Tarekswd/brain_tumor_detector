import cv2
import os
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from keras.utils import normalize
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
image_directory="datasets/"
no_tumor_images=os.listdir(image_directory+"no/")
yes_tumor_images=os.listdir(image_directory+"yes/")
dataset=[]
labels=[]

print("No Tumor Images: ",len(no_tumor_images))
print("Yes Tumor Images: ",len(yes_tumor_images))


for i , image_name in enumerate(no_tumor_images):
    if image_name.split(".")[1]=="jpg":
        image=cv2.imread(image_directory+"no/"+image_name)
        image=cv2.resize(image,(256,256))
        image=Image.fromarray(image, "RGB")
        
        dataset.append(np.array(image))
        labels.append(0)
for i , image_name in enumerate(yes_tumor_images):
    if image_name.split(".")[1]=="jpg":
        image=cv2.imread(image_directory+"yes/"+image_name)
        image=cv2.resize(image,(256,256))
        image=Image.fromarray(image, "RGB")

        dataset.append(np.array(image))
        labels.append(1)
print("Dataset Length: ",len(dataset))
print("Labels Length: ",len(labels))
dataset=np.array(dataset)
labels=np.array(labels)

X_train,X_test,y_train,y_test=train_test_split(dataset,labels,test_size=0.2,random_state=42)
print("Training Data Shape: ",X_train.shape)
print("Testing Data Shape: ",X_test.shape)

X_train= normalize(X_train, axis=1)
X_test= normalize(X_test, axis=1)

model=Sequential()
model.add(Conv2D(128,(3,3),activation="relu",input_shape=(256,256,3), padding="same"))
model.add(MaxPooling2D(2,2))    
model.add(Conv2D(128,(3,3),activation="relu",kernel_initializer="he_uniform"))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(256,(3,3),activation="relu"))
model.add(MaxPooling2D(2,2))
model.add(Flatten())
model.add(Dense(128,activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(1,activation="sigmoid"))
model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
model.fit(X_train,y_train,epochs=4,batch_size=8,validation_data=(X_test,y_test),shuffle=True)
model.save("BrainTumorDetectionModel.h5")