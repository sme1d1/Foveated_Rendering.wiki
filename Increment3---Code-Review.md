For Team Fovea deep learning project, we sought out to create a foveated image approximation and reconstruction method. Originally we explored GANS - Generative Adversarial Networks for our reconstruction but after developing our image foveation method, we pursued image generation through auto encoders. This was primarily because autoencoders allowed a more direct method for inducing our foveated images into the model. 

GAN development - cat generation:

![gancat1](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/gancat1.png?raw=true "gancat1")
---
![gancat2](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/gancat2.png?raw=true "gancat2")

Initially, Dietrich Kruse focused on the method for creating foveat images and Scott McElfresh focused on image reconstruction. Working through the process, we ended up collaborating on both to overcome challenges we were facing individually. 

Program Code Review:

After our library imports, the program starts with our image dataset creation. For our project we used the cat directory  of the Kaggle image library: https://www.kaggle.com/andrewmvd/animal-faces . This directory is comprised of 5153 images of cat faces. 


```python

path = './images/cat/'  # location of our image
rowcol = 64  # pixel dimensions for row and columns of our resized images
training_data = []  # temp list
savepath = './imgdb' # save path for .npy file
'''
# for generating our dataset
for img in os.listdir(path):
    # print(img.title())
    pic = cv2.imread(os.path.join(path, img))  # read the images in the path
    #pic = pic[:, :, ::-1]
    pic = cv2.resize(pic, (rowcol, rowcol))  # resize to square)
    pic = cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)  # convert images to RGB
    training_data.append(pic)  # append dataset

np.save(os.path.join(savepath, 'catcolor.npy'), np.array(training_data))  # save as .npy

X = np.load('./imgdb/catcolor.npy')
print(X.shape)
```
In this section we define our image resize (64x64 pixels), the savepath for our numpy dataset (/imgdb), and create a list to append images to.
Every image in the cat directory is a read in OpenCV, resized to 64 x 64, and gets converted from BGR to RGB (we're using OpenCV to read images but matplotlib.pylot.imshow to display images - the former operates in a BGR color space and the later in an RGB color space). These images are appended to a list and then saved as a numpy array that can be loaded as 'X'. 

Next we define our sparse method that creates our representation of a foveated image. The we define the fovea as the center of each image, perform a log polar transform on the image, record the inverse exponential distribution of pixels across the log polar transformed image, reverse the log polar transfom, and then alter the pixels we recorded. 

```python
def sparse(img, dist_scale):
    # Save Height and Width of Image to variables
    H = len(img[:, 0])
    W = len(img[0, :])

    # Set (x0, y0) to be pixel coordinates of the center of the image
    x0 = W / 2
    y0 = H / 2
    center = (x0, y0)

    # Calculate radius as the distance from the center of the image to the corner.
    r = np.sqrt(x0 ** 2 + y0 ** 2)

    # Initialize Variables
    size = (W, H)

    # Perform Log Polar Transform
    warp = cv2.warpPolar(img, size, center, r, 256)

    # Transform Log Polar back to Cartesian
    warp_recovered = cv2.warpPolar(warp, size, center, r, flags=256 + 16)

    a = dist_scale
    # Calculate y values using inverse exponential equation
    log_dist = np.zeros(len(linear_dist))
    for i in range(len(linear_dist)):
        log_dist[i] = np.exp(-a * linear_dist[i])

```
The method sparse takes in an image and dist_scale value as inputs. Sparse determines the image size and image center (our fovea). Then a radius is determined as the diagonal to the image corner. The radius is used in our cartesian reconstruction after a log polar transform is performed on the image. We determine the linear distribution across the image and the dist scale is a scaling factor for the distribution which gets transformed into an inverse exponential distribution.

In an ideal application, we would only be rendering the logarithmic distribution of an image and then process the remaining pixels with an algorithm, ideally resulting in rendering speed increase. That is the whole concept in a nutshell. We weren't able to develop this full system so we do an approximation where instead, we record the colors of our original image and fill the inverse log distribution randomly with those colors. Earlier in development, we were replacing those pixels with white, but the reconstruction used those values and generated images were very light. 

![light_reconstruction](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/light.png?raw=true "light_reconstruction")


```python
 # Deepcopy warped image to preserve original
    warp_sparse = deepcopy(warp)

    columns = W
    rows = H

   # Loop through num_pixels
    pix = []
    for x in range(rows):
        for y in range(columns):
            px = img[y, x]
            tempix = []
        for x in px:
            tempix.append(x)
        pix.append(tempix)

    # create our color set
    colorset = []
    for x in pix:
        if x not in colorset:
            colorset.append(x)

    pixrange = len(pix)
```
This section loops through the image and creates a list of the RGB values of each pixel. Next we get the pixels that would have been removed with our log distribution and their indices. Those pixels are replaced with the color values recorded in our color array list. Finally the image is converted back into a cartesian representation and returned. 

To convert the RGB values to an integer, this formula is used:

   rgb = 65536 * red + 256 * green + blue

```python
    #print(random.randrange(0,pixrange,1))
    # Loop through columns of warped image
    for i in range(columns - 1):

        # Get desired number of pixels to replace based on exponential distribution
        num_pixels = round(rows - (rows * log_dist[i]))

        # Generate array of random pixel indices with length num_pixels
        random_pixels = np.round(random.sample(range(rows), k=num_pixels)).astype('int')

        # Convert desired pixels to colors from original image
        for j in range(len(random_pixels) - 1):
            pixInd = random.randrange(0, pixrange, 1)
            red = pix[pixInd][0]
            green = pix[pixInd][1]
            blue = pix[pixInd][2]
            rgb = 65536 * red + 256 * green + blue
            warp_sparse[random_pixels[j], i] = rgb

    # Recover image from sparse warp
    sparse_recovered = cv2.warpPolar(warp_sparse, size, center, r, flags=256 + 16)

    return sparse_recovered
```
Next the program loads our original cat data set and runs the images through sparse. It saves those returned images and creates a new data set of them. This allows us to then load both the original and sparse datasets (commenting out the dataset creation sections). 

```python
# Load Dataset

filename = './imgdb/catcolor.npy'
X = np.load(filename)  # load dataset

print(X.shape)

plt.imshow(X[1])
plt.show()
a = .6
#generate sparse images
savepath = './imgdb'
sparsecats = []
Xlen = len(X) - 1
for i in range(Xlen):
    pic = sparse(X[i], a)
    plt.imsave('./images/savesparse_fill/sparse_%i.png'%i, pic)

savepath = './imgdb'
path_sparse = './images/savesparse_fill'
sparse_data = []
# for generating our dataset
for img in os.listdir(path_sparse):
    # print(img.title())
    pic = cv2.imread(os.path.join(path_sparse, img))  # read the images in the path
    pic = pic[:, :, ::-1]
    sparse_data.append(pic)  # append dataset

np.save(os.path.join(savepath, 'sparse.npy'), np.array(sparse_data))  # save as .npy
```

Full and Sparse image datasets are loaded as X and Z then normalized by dividing by 255.0. A training set from the full image set is created and test set from the sparse images. Utilizing the random_state argument in train_test_split ensures that the sets will be consistent in sizes and that our testing images will not be part of our training set. 

```python
filename = './imgdb/sparse.npy'
Z = np.load(filename)
Z = Z.astype('float32') / 255.0
# print(Z.shape)
# plt.imshow(Z[1])
# plt.show()

filename = './imgdb/catcolor.npy'
X = np.load(filename)
X = X.astype('float32') / 255.0
# plt.imshow(X[1])
# plt.show()

image_shape2 = X.shape[1:]
# print(image_shape2)
shapeSize2 = np.prod(X.shape[1:])

randstate = 50  # change for different input images

x_train1, x_test = train_test_split(Z, test_size=0.25, random_state=randstate)
x_train, x_test1 = train_test_split(X, test_size=0.25, random_state=randstate)

x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))
```

Finally we define our undercomplete autoencoder. I kept a large output representation (encoding_dim) of 3072 which is a compression factor of 4 for the input images ( 65 * 64 * 3 = 12288 ). Our encoder goes from our initial input dimension to a dense layer of 1024 neurons and then bottlenecks to a layer with 512 neurons. Each hidden layer also includes a batch normalization and uses Leaky Relu activation. Batch normalization greatly improved our image color range and contrast output and also decreased training time (the model stabilizes around 80 epochs). Like in our GAN model, Leaky Relu prevents 'dead-pixels' by not allowing values to ever reach zero. 

Output before batch normalization:
![before_bn](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/fill_cats.png?raw=true "before_bn")

After batch normalization:
![bnorm](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/bnorm.png?raw=true "bnorm")

```python
image_size_squared = (64 ** 2) * 3

# this is the size of our encoded representations
encoding_dim = 3072 # -> compression of factor 4

# this is our input image placeholder
input_img = Input(shape=(image_size_squared,))

# Define our encoder 

hidden_layer1 = Dense(1024)(input_img)  # add hidden layer
hidden_layer1 = BatchNormalization()(hidden_layer1)
hidden_layer1 = LeakyReLU()(hidden_layer1)

hidden_layer = Dense(512)(hidden_layer1)  # add hidden layer
hidden_layer = BatchNormalization()(hidden_layer)
hidden_layer = LeakyReLU()(hidden_layer)

encoded = Dense(encoding_dim)(hidden_layer)
encoded = LeakyReLU()(encoded)

decoded = Dense(image_size_squared, activation='sigmoid')(encoded)


autoencoder = Model(input_img, decoded)

# Creating a model for encoder (predictions to display test images)
encoder = Model(input_img, encoded)
encoded_input = Input(shape=(encoding_dim,))
```
Our decoder is created as a single dense layer which is inputted the last layer of the encoder, which is of our encoding dimension size. Decoder complexity was experimented with (mirroring the architecture to the encoder) but the images generated from the network has less clarity.

![more_complex150](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/more_complex150.png?raw=true "more_complex150")

The simpler model that produced better results was chosen instead of continuing to pursue solutions to improving the more complex one.

```python
# Input last layer from encoder as input to decoder
decoder_layer = autoencoder.layers[-1]
decoder = Model(encoded_input, decoder_layer(encoded_input))

autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

history = autoencoder.fit(x_train, x_train,
                          epochs=100,
                          batch_size=2048,
                          shuffle=True,
                          verbose=2,
                          validation_data=(x_test, x_test))

# saving whole model
autoencoder.save('autoencoder_model.h5')
encoder.save('encoder_model.h5')
decoder.save('decoder_model.h5')

from keras.models import load_model

encoder = load_model('encoder_model.h5', compile=False)
decoder = load_model('decoder_model.h5', compile=False)
autoencoder = load_model('autoencoder_model.h5', compile=False)

# Create predictions

encoded_imgs = encoder.predict(x_test)
decoded_imgs = decoder.predict(encoded_imgs)
```

The autoencoder was trained and encoder, decoder, and autoencoder models and weights saved. After training, only the datasets and models need loaded to run predictions and generate images. Originally the model was trained with a batch size of 2048 but after experimentation, a batch size of 128 was chosen for image output.

Batch size: 128

![128](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/128.png?raw=true "128")

Batch size: 256

![256](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/256.png?raw=true "256")

Batch size: 512

![512](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/512.png?raw=true "512")

Batch size: 1024

![1024](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/1024.png?raw=true "1024")



```python
# Plot our images and reconstructions
n = 20  # How many images to display
plotrow = 4
plot1 = plt.figure(figsize=(20, 4))

for i in range(n):
    # Display original
    ax = plt.subplot(plotrow, n-10, i + 1)
    plt.imshow(x_test[i].reshape(rowcol, rowcol, 3))
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Display reconstruction
    ax = plt.subplot(plotrow, n-10, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(rowcol, rowcol, 3))
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    ax = plt.subplot(plotrow, n-10, i + 1)
    plt.imshow(x_test[i].reshape(rowcol, rowcol, 3))
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Display reconstruction
    ax = plt.subplot(plotrow, n-10, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(rowcol, rowcol, 3))
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

plt.show()

'''
# "Loss Plot"
plot3 = plt.figure(4)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()

'''
```
In the end we plot 2 rows of the sparse images and two rows of generated images. To view results on different images with in the dataset, the variable randstate can be changed to change the testing and training sets. 
---
Batch size: 2048 - cat generations

![cats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/cats.png?raw=true "cats")
![morecats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/morecats.png?raw=true "morecats")
![evenmorecats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/evenmorecats.png?raw=true "evenmorecats")
---

Batch size: 128 - cat generations
![cats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/cats128.png?raw=true "cats")
![morecats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/morecats128.png?raw=true "morecats")
![morecats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/moremorecats128.png?raw=true "moremorecats")
![evenmorecats](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/evenmorecats128.png?raw=true "evenmorecats")

Final Build Loss Plot:
![finalbuild_loss](https://github.com/sme1d1/Foveated_Rendering/blob/main/images/finalbuild_loss.png?raw=true "finalbuild_loss")

-- Scott McElfresh 2021 -- 
