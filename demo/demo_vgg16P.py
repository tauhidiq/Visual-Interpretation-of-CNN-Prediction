# %%
# importing the necessary dependencies
from demo.layers import Fixations
# from urllib.request import urlretrieve
from demo.utils import *
import caffe
import os
import glob

try:
    from urllib.request import urlretrieve
except:
    from urllib import urlretrieve
# from utils import *

# BACKEND = 'tf'
BACKEND = 'caffe'

if BACKEND == 'tf':
    from demo.tf_helpers import Net, Data
else:
    from caffe.proto import caffe_pb2
    import caffe

# % matplotlib
# inline

# %%

# initializing the model
caffe.set_mode_gpu()
caffe.set_device(0)

if BACKEND == 'tf':
    model_path = os.path.join('../models', 'vgg_16', 'vgg16.ckpt.data-00000-of-00001')
    index_path = os.path.join('../models', 'vgg_16', 'vgg16.ckpt.index')
    graph_path = os.path.join('../models', 'vgg_16', 'vgg16.ckpt.meta')
    checkpoint_path = os.path.join('../models', 'vgg_16', 'checkpoint')
    if not os.path.isfile(model_path):
        # currently downloading google drive files through urlretrieve does not work, please download them manually
        print('Downloading VGG-16 weights...')
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbUXhpZWl6eTd4eEk/view?usp=sharing', model_path)
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbTU9JbW82OWJhMEk/view?usp=sharing', checkpoint_path)
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbS1JZMDdyNkNZODQ/view?usp=sharing', graph_path)
        urlretrieve('https://drive.google.com/file/d/0B7_JBKQvp2qbbFZ4SHprSGtESDA/view?usp=sharing', index_path)

    net = Net('../models/vgg_16/vgg16.ckpt.meta', '../models/vgg_16/vgg16.ckpt')

else:
    # Specifying to use the GPU
    # caffe.set_mode_gpu()
    # caffe.set_device(0)

    model_path = os.path.join('../models', 'vgg_16', 'VGG_ILSVRC_16_layers.caffemodel')
    if not os.path.isfile(model_path):
        print('Downloading VGG-16 weights...')
        urlretrieve("http://www.robots.ox.ac.uk/~vgg/software/very_deep/caffe/VGG_ILSVRC_16_layers.caffemodel",
                    model_path)

    net = caffe.Classifier('../models/vgg_16/deploy.prototxt', model_path, channel_swap=(2, 1, 0))

Wc = 1
Wp = 1
layers = Fixations(net, Wc, Wp)


# Sanity Checks: Model-parameter Randomizaation
def randomize (layernm):
    np.random.shuffle(net.params[layernm][0].data)
    np.random.shuffle(net.params[layernm][0].data)
    np.random.shuffle(net.params[layernm][0].data)

# randomize('fc8')
# randomize('fc7')
# randomize('fc6')
# randomize('conv5_3')
# randomize('conv5_2')
# randomize('conv5_1')
# randomize('conv4_3')
# randomize('conv4_2')
# randomize('conv4_1')
# randomize('conv3_3')
# randomize('conv3_2')
# randomize('conv3_1')
# randomize('conv2_2')
# randomize('conv2_1')
# randomize('conv1_2')

def vgg(points, inc, resFac):
    if BACKEND == 'tf':
        points = layers.fc(points=points, layer='fc3', prevLayer='fc2')
        points = layers.fc(points=points, layer='fc2', prevLayer='fc1')
        points = layers.fc(points=points, layer='fc1', prevLayer='pool4_1')
    else:
        points = layers.fc(points=points, layer='fc8', prevLayer='fc7', prepreVLayer='fc6')
        points = layers.fc(points=points, layer='fc7', prevLayer='fc6', prepreVLayer='pool5')
        points = layers.fc(points=points, layer='fc6', prevLayer='pool5', prepreVLayer='conv5_3')

    points = layers.pool(points=points, prevLayer='conv5_3', K=2, S=2)
    points = layers.conv(points=points, layer='conv5_3', prevLayer='conv5_2', prepreVLayer='conv5_1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv5_2', prevLayer='conv5_1', prepreVLayer='pool4', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv5_1', prevLayer='pool4', prepreVLayer='conv4_3', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv4_3', K=2, S=2)
    points = layers.conv(points=points, layer='conv4_3', prevLayer='conv4_2', prepreVLayer='conv4_1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv4_2', prevLayer='conv4_1', prepreVLayer='pool3', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv4_1', prevLayer='pool3', prepreVLayer='conv3_3', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv3_3', K=2, S=2)
    points = layers.conv(points=points, layer='conv3_3', prevLayer='conv3_2', prepreVLayer='conv3_1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv3_2', prevLayer='conv3_1', prepreVLayer='pool2', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv3_1', prevLayer='pool2', prepreVLayer='conv2_2', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv2_2', K=2, S=2)
    points = layers.conv(points=points, layer='conv2_2', prevLayer='conv2_1', prepreVLayer='pool1', K=3, S=1, P=1)
    points = layers.conv(points=points, layer='conv2_1', prevLayer='pool1', prepreVLayer='conv1_2', K=3, S=1, P=1)
    points = layers.pool(points=points, prevLayer='conv1_2', K=2, S=2)
    points = layers.data(points=points, inc=inc, resFac=resFac)

    return points


img_FOLDER = "/media/pran/Dataset/Imagenet Validation Set/ILSVRC2012_img_val/"
## img_FOLDER = "/media/pran/Dataset/Imagenet Validation Set/adversial/"
img_FOLDER = "/media/pran/My Drive/Project/cnn-fixation-pran-experiments/Experiment 1 (Sub Eval)/val data/n01440764/"
data_path = os.path.join(img_FOLDER, '*JPEG')
files = glob.glob(data_path)
counter =1
# for img_path in files:
#     img_path = "img_comparisn/missclassification.jpg"
#     img_path = "img_comparisn/ILSVRC2012_val_00000003.JPEG"
#     img_path = "img_comparisn/"+str(i)+"_pert.jpeg"

    # img_path = files[counter]
    # counter=counter+1
# img_path = "img_comparisn/s_cat_dog.png"
# img_path = "img_comparisn/snake.jpg"
# img_path = "img_comparisn/spider.png"
#
#
for i in range(0, 10):
    img_path = "img_comparisn/"+str(i)+"_pert.jpeg"
#     img_path = "img_comparisn/ILSVRC2012_val_0000000" + str(i+1) + ".JPEG"
#     img_path = "img_comparisn/ILSVRC2012_val_00000005.JPEG"
#     img_path = "img_comparisn/4_pert.jpeg"
#
    img_path = "img_comparisn/s_cat_dog.png"

#     img_path = "img_comparisn/snake.jpg"
#     img_path = "img_comparisn/spider.png"
#     img_path = "img_comparisn/pizza.png"
#     img_path = "img_comparisn/junco.JPEG"
#     img_path = "img_comparisn/missclassification.jpg"
#     img_path = "img_comparisn/ILSVRC2012_val_00000005.JPEG"
#     img_path = "img_comparisn/4_pert.jpeg"

# for img_path in files:
    img, offset, resFac, newSize = imgPreprocess(img_path=img_path, size=227)
    net.image_dims = newSize
    points, image_label = pred(net, img)
    points = vgg(points, offset, resFac)
    visualize(img_path, points, diag_percent=0.1, image_label=image_label)


