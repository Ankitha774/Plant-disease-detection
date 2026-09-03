import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.models import Sequential
import warnings
warnings.filterwarnings("ignore")

tf.random.set_seed(42)
np.random.seed(42)

# paths
dataset_path = os.path.join(os.getcwd(),'dataset')
print(os.listdir(dataset_path))

train_path = os.path.join(dataset_path,'train')
test_path = os.path.join(dataset_path,'test')
validation_path=os.path.join(dataset_path,'validation')

# look into images

folders = os.listdir(dataset_path)
print("Folder:",folders)
subfolder_length_dictionary = {folder:{} for folder in folders}
print("subfolder length dictionary",subfolder_length_dictionary)
for folder in folders:
  print(f"\n Present folder: {folder}\n")
  subfolders = os.listdir(os.path.join(dataset_path,folder))
  for subfolder in subfolders:
    print(f"subfolders inside {folder}:",subfolder)
    subfolder_length = len(os.listdir(os.path.join(dataset_path,folder,subfolder)))
    subfolder_length_dictionary[folder][subfolder]=subfolder_length

# extract the subfolder names and their respective lengths for plotting
subfolder_names = list(subfolder_length_dictionary['train'].keys())
train_lengths = list(subfolder_length_dictionary['train'].values())
test_lengths = list(subfolder_length_dictionary['test'].values())
val_lengths = list(subfolder_length_dictionary['validation'].values())

x = np.arange(len(subfolder_names))
width = 0.3

fig,ax = plt.subplots(figsize=(10,6))
rects1 = ax.bar(x-width,train_lengths,width,label='Train')
rects2 = ax.bar(x,test_lengths,width,label='Test')
rects3 = ax.bar(x+width,val_lengths,width,label='validation')

ax.set_ylabel('Number of Images')
ax.set_title('Distribution of Images in each folder')
ax.set_xticks(x)
ax.set_xticklabels(subfolder_names,rotation=45,ha='right')
ax.legend()
plt.tight_layout()
plt.show()


# create a grid to display the images
num_cols = 3
num_rows = 5

# create a matplotlib figure and axis
fig,axes = plt.subplots(num_rows,num_cols,figsize=(16,12))
axes =  axes.ravel()

for i, subfolder in enumerate(subfolders):
  img = os.listdir(os.path.join(train_path,subfolder))[0]
  img_path = os.path.join(train_path,subfolder,img)
  img = mpimg.imread(img_path)
  axes[i].imshow(img)
  axes[i].axis('off')
  axes[i].set_title(subfolder,color='black',fontsize=10)
plt.tight_layout()
plt.show()

batch_size = 32
image_shape=(256,256)
train_datagen = ImageDataGenerator(rescale=1/255,shear_range=0.2,horizontal_flip=True,vertical_flip=True,brightness_range=[0.5,1.5],rotation_range=40,zoom_range=0.2)
train_generator = train_datagen.flow_from_directory(train_path,target_size=image_shape,batch_size=batch_size,class_mode='categorical')

# create ImageDataGenerator for validation data without augmentation
validation_datagen = ImageDataGenerator(rescale=1/255)
validation_generator = validation_datagen.flow_from_directory(validation_path,target_size=image_shape,batch_size=batch_size,class_mode='categorical')

#create ImageDatagenerator for test data without augmentation
test_datagen = ImageDataGenerator(rescale=1/255)
test_generator = test_datagen.flow_from_directory(test_path,target_size=image_shape,batch_size=batch_size,class_mode='categorical',shuffle=False)

#convolutional neural network
model = Sequential()
model.add(Conv2D(32,(3,3),activation='relu',input_shape=(256,256,3)))
model.add(MaxPooling2D(pool_size=(2,2)))
#add another 2d convolutional layer with 64 filters and 3*3 kernel, relu activation
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

#3rd
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
#4th
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

#flatten the output to 1d array
model.add(Flatten())
#add dense layer with 512 units and relu activation
model.add(Dense(512,activation='relu'))
#add a dropout layer with dropout rate 0.2 to prevent overfitting
model.add(Dropout(0.2))
#add another dense layer with 128 units and relu activation
model.add(Dense(128,activation='relu'))
#add the output layer with 15 units and softmax activation for multiclass
model.add(Dense(15,activation='softmax'))

#compile the model with adam optimizer, categorical crossentropy loss, accuracy as the metric
model.compile(tf.keras.optimizers.Adam(),loss='categorical_crossentropy',metrics=['accuracy'])

#define the model checkpoint callback to save the best weights during training
checkpoint_callback=ModelCheckpoint("best_epoch_weights.h5",monitor='val_accuracy',save_best_only=True,mode='max',verbose=1)
print(model.summary())

# train the cnn model
epochs=30
steps_per_epoch = train_generator.n//batch_size
validation_steps=validation_generator.n//batch_size

history = model.fit(train_generator,steps_per_epoch=steps_per_epoch,epochs=epochs,validation_data=validation_generator,validation_steps=validation_steps,callbacks=[checkpoint_callback])
best_epoch = np.argmax(history.history['val_accuracy'])+1
print(f"Best epoch is ---> epoch {best_epoch}")

# load the weights of the best model
best_model = model
#compile the best_model with adam optimizer, categorical crossentropy loss, accuracy as metrics
best_model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
best_model.load_weights(r'best_epoch_weights.h5')
#save the entire model
best_model.save("plant_leaf_diseases_model.h5")
#indicate the training is complete
print("Training is done and the best model is saved")

#model evaluation on test set
evaluation=best_model.evaluate(test_generator,verbose=0)
print(f"Test Accuracy={round(evaluation[1],2)}")
print(f"Test Loss = {round(evaluation[0],3)}")

# training and validation performance visualization
plt.figure(figsize=(10,6))
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train','Validaton'],loc='upper left')
plt.grid(True)
plt.show()


plt.figure(figsize=(10,6))
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train','validation'],loc='upper left')
plt.grid(True)
plt.show()


