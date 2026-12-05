#!/usr/bin/env python
# coding: utf-8

# In[1]:


from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from imutils.video import VideoStream
import numpy as np
import cv2
import imutils 


# In[2]:


def detect_predict_facemask(frame, faceNet, maskNet ):
  # Grab the dimensions of the frames and then construct a blob from it 
  (h, w) = frame.shape[:2]
  blob = cv2.dnn.blobFromImage(frame, 1.0, (224,224), (104.0, 177.0, 123.0))
  # Pass the blob through the network and obtain the face detection
  faceNet.setInput(blob)
  detections = faceNet.forward()
  
  # Initiakize our list of faces, their corresponding locations, and the list of predictions from our face mask network 
  faces = []
  locs = []
  preds = []

  # Loop over the detections 
  for i in range(0, detections.shape[2]):
    # Extract the confidences(i.e. probability)  associated with the detection 
    confidence = detections[0,0,i,2]
    # filter out weak detections by ensuring the confidence is greater than min confidence
    if confidence > 0.5:
      # compute the (x, y)-coordinates of the bounding box for
      # the object
      box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
      (startX, startY, endX, endY) = box.astype("int")

      # ensure the bounding boxex fall within the dimensions of the frame
      (startX, startY) = (max(0, startX), max(0, startY))
      (endX, endY) = (min(w-1, endX), min(h-1,endY) )
      # Extract the face , convert it from BGR to RGB channel , resize it to  224*224 
      face = frame[startY:endY, startX:endX] 
      face =  cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
      face =  cv2.resize(face, (224,224))
      face =  img_to_array(face)
      face =  preprocess_input(face)
      # Add the face and bounding boxes to their respective lists 
      faces.append(face)
      locs.append((startX, startY, endX, endY))

  # Only make a predictions if at least one face was detected
  if len(faces) > 0:
    faces = np.array(faces, dtype="float32")
    preds = maskNet.predict(faces, batch_size=32)

  # Return a 2 tupleof the face locations and their corresponding locations
  return (locs, preds) # locs is stands for location of face


# Load facedetector model

# In[3]:


prototxtPath =( r"deploy.prototxt")
weightsPath =( r"res10_300x300_ssd_iter_140000.caffemodel")
faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)


# Load face mask detector from disk

# In[4]:


try:
  maskNet = load_model("face_mask_detector.model", compile=False)
except (ValueError, TypeError):
  # Keras 3 rejects legacy H5 files without .h5 extension and DepthwiseConv2D(groups=1)
  import keras
  from keras.src.legacy.saving import legacy_h5_format

  class _CompatDepthwiseConv2D(keras.layers.DepthwiseConv2D):
    def __init__(self, **kwargs):
      kwargs.pop("groups", None)
      super().__init__(**kwargs)

  maskNet = legacy_h5_format.load_model_from_hdf5(
      "face_mask_detector.model",
      custom_objects={"DepthwiseConv2D": _CompatDepthwiseConv2D},
      compile=False,
  )


# **Initialize the video stream**

# In[5]:


print("Start video stream for mask dection...")


# **Loop over the frames from the video stream**

# In[ ]:


Vstream = VideoStream(src=0).start()
print("If you want to exit press 'q' ...")
while True:
  # Grab the frame from the threaded video stream and resize it to have a max width of 400px
  
  frame = Vstream.read()
  frame = imutils.resize( frame, width=400 )

  # detect faces in the frame and determine if they are wearing a face mask or not
  (locs, predicts) = detect_predict_facemask(frame, faceNet, maskNet )

  # Loop over the detected face locations and their corresponding locations 
  for (box, pred) in zip(locs, predicts):
    # Unpack the bounding box and predictions
    (startx, starty, endx, endy) = box
    (mask, without_mask) = pred

    # Determine the label and color we will use to draw the bounding box and text
    label = "Very good" if mask > without_mask else "Please wear a mask"
    color = (0,255,0) if label == "Very good" else (0,0,255)

    # Display the label and bounding box rectangle on the output frame 
    cv2.putText(frame, label, (startx, starty - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
    cv2.rectangle(frame, (startx, starty), (endx, endy), color, 2)

  # Show the output frame
  cv2.imshow("Frame",frame)
  key = cv2.waitKey(1) & 0xFF

  #If the 'q' key was pressed, break the loop
  if key == ord("q"):
    break

# Clean India Green India
cv2.destroyAllWindows()
Vstream.stop()


# In[ ]:




