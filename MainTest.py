import cv2
from PIL import Image
import numpy as np
from keras.models import load_model
model=load_model("BrainTumorDetectionModel.h5")
image= cv2.imread("pred/pred5.jpg")
image=cv2.resize(image,(256,256))
image=Image.fromarray(image,"RGB")
image=image.resize((256,256))
image=np.array(image)

#print("Image: ",image)
input=np.expand_dims(image,axis=0)
result=model.predict(input)
print("Result: ",result)

image=cv2.imread("pred/pred0.jpg")
image=cv2.resize(image,(256,256))
image=Image.fromarray(image,"RGB")  
image=image.resize((256,256))
image=np.array(image)
input2=np.expand_dims(image,axis=0)
result2=model.predict(input2)
print("Result for input 2 is : ",result2)

