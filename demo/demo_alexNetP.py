#%%

#importing the necessary dependencies

# import numpy as np
# import demo.layers.Fixations
# from caffe.proto import caffe_pb2
# from urllib import urlretrieve

from demo.layers import Fixations
from urllib.request import urlretrieve
from demo.utils import *
import caffe
import os
import glob
# %matplotlib inline

#%%

#initializing the model

# Specifying to use the GPU
caffe.set_mode_gpu()
caffe.set_device(0)

model_path = os.path.join('../models', 'bvlc_alexnet', 'bvlc_alexnet.caffemodel')
if not os.path.isfile(model_path):
        print('Downloading AlexNet weights...')
        urlretrieve ("http://dl.caffe.berkeleyvision.org/bvlc_alexnet.caffemodel", model_path)

net = caffe.Classifier('../models/bvlc_alexnet/deploy.prototxt', model_path, channel_swap=(2,1,0))
Wc = 1
Wp = 1
layers = Fixations(net, Wc, Wp)

def randomize (layernm):
    # a = net.params[layernm][0].data
    # sh = len(a.shape)
    # noise = np.random.normal(0, 1, (a.shape[0], a.shape[1]))
    # net.params[layer][0].data = net.params[layer][0].data + noise
    np.random.shuffle(net.params[layernm][0].data)
    np.random.shuffle(net.params[layernm][0].data)
    np.random.shuffle(net.params[layernm][0].data)

# Sanity Checks: Model-parameter Randomizaation
# randomize('fc8')
# randomize('fc7')
# randomize('fc6')
# randomize('conv5')
# randomize('conv4')
# randomize('conv3')
# randomize('conv2')
# randomize('conv1')




def alexNet(points, inc, resFac):

    points = layers.fc(points=points, layer='fc8', prevLayer='fc7', prepreVLayer='fc6')
    points = layers.fc(points=points, layer='fc7', prevLayer='fc6', prepreVLayer='pool5')
    points = layers.fc(points=points, layer='fc6', prevLayer='pool5', prepreVLayer='conv5')
    # 6*6
    points = layers.pool(points=points, prevLayer='conv5', K=3, S=2)
    # 13*13
    points = layers.conv(points=points,  layer='conv5', prevLayer='conv4', prepreVLayer='conv3', K=3, S=1, P=1, group=True)

    # points_n =


    # 13*13
    points = layers.conv(points=points,  layer='conv4', prevLayer='conv3', prepreVLayer='pool2', K=3, S=1, P=1, group=True)
    # 13*13
    points = layers.conv(points=points,  layer='conv3', prevLayer='pool2', prepreVLayer='conv2', K=3, S=1, P=1)

    # 13*13
    points = layers.pool(points=points, prevLayer='conv2', K=3, S=2)
    # 27*27
    points = layers.conv(points=points,  layer='conv2', prevLayer='pool1', prepreVLayer='conv1', K=5, S=1, P=2, group=True)
    # 27*27
    points = layers.pool(points=points, prevLayer='conv1', K=3, S=2)
    # 55*55
    #visualize_interLayer(points)
    points = layers.conv(points=points,  layer='conv1', prevLayer='data', prepreVLayer='', K=11, S=4, P=0)
    # 227*227- stride 4
    points = layers.data(points=points, inc=inc, resFac=resFac)
    return points




# Traverse Datset
# img_FOLDER = "/media/pran/Dataset/Imagenet Validation Set/ILSVRC2012_img_val/"
# # img_FOLDER = "/media/pran/Dataset/Imagenet Validation Set/MNIST_testSample/"
# data_path = os.path.join(img_FOLDER,'*JPEG')
# files = glob.glob(data_path)
# IMG_data = []
# for img_path in files:

for i in range(0, 10):
    img_path = "img_comparisn/"+str(i)+"_pert.jpeg"
    # img_path = "img_comparisn/ILSVRC2012_val_0000000" + str(i+1) + ".JPEG"
    # img_path = "img_comparisn/ILSVRC2012_val_00000005.JPEG"
    # img_path = "img_comparisn/snake.jpg"
    # img_path = "img_comparisn/spider.png"
    img_path = "img_comparisn/s_cat_dog.png"
    # img_path = "img_comparisn/junco.JPEG"
    # img_path = "img_comparisn/missclassification.jpg"
    # img_path = "img_comparisn/test_0.png"
    # img_path = "img_comparisn/4_pert.jpeg"

    img, offset, resFac, newSize = imgPreprocess(img_path=img_path, size=227)
    net.image_dims = newSize
    points, image_label = pred(net, img)
    points = alexNet(points, offset, resFac)
    visualize(img_path, points, diag_percent=0.1, image_label=image_label)
